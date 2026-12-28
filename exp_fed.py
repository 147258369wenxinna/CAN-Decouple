"""RQ3: does federated aggregation change the generalization-robustness coupling?

Four LOVO folds.  In each fold the three training vehicles are clients and the
held-out vehicle is the target.  Global model = residual GCN; compare

    fedavg | fedprox (mu) | fedavg_at | fedprox_at

FedProx adds mu/2 ||w - w_round_start||^2 to each local objective.  Feature
normalisation and the decision threshold use training clients only; the target
vehicle never informs either.

Usage
    python3 exp_fed.py --quick
    python3 exp_fed.py --methods fedavg,fedprox,fedavg_at,fedprox_at \
        --seeds 3 --rounds 15 --local-epochs 2
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

import exp_coupling as ec
from features import feature_stats, normalize, topk_adjacency
from model import build_model, param_count
from train import (
    best_threshold, calibrated_prob, fedavg, fit_temperature,
    predict_logits, set_device, tensors,
)

METHODS = ("fedavg", "fedprox", "fedavg_at", "fedprox_at")


def _client_view(src: dict, mu, sd, cfg: dict) -> dict:
    out = {}
    for key in ("tr", "va"):
        d = src[key]
        X = normalize(d["X"], mu, sd)
        if cfg["clip"] > 0:
            X = np.clip(X, -cfg["clip"], cfg["clip"]).astype(np.float32)
        out[key] = dict(
            X=X, A=topk_adjacency(d["A"], cfg["topk"]),
            y=d["y"], at=d["at"],
        )
    return out


def _target_view(d: dict, mu, sd, cfg: dict) -> dict:
    X = normalize(d["X"], mu, sd)
    if cfg["clip"] > 0:
        X = np.clip(X, -cfg["clip"], cfg["clip"]).astype(np.float32)
    return dict(X=X, A=topk_adjacency(d["A"], cfg["topk"]),
                y=d["y"], at=d["at"])


def _pool_val(clients: list[dict]):
    X = torch.cat([c["va_t"][0] for c in clients])
    A = torch.cat([c["va_t"][1] for c in clients])
    y = torch.cat([c["va_t"][2] for c in clients]).cpu().numpy()
    return X, A, y


def run(cfg: dict) -> None:
    set_device(cfg["device"])
    families = [f.strip() for f in cfg["families"].split(",") if f.strip()]
    os.makedirs(cfg["cache"], exist_ok=True)
    os.makedirs(cfg["out"], exist_ok=True)
    groups = ec.get_groups(cfg["data"], families, cfg)

    raw = os.path.join(cfg["out"], "raw_fed.csv")
    done = ec._load_done(raw) if os.path.exists(raw) else set()
    seeds = list(range(cfg["seed0"], cfg["seed0"] + cfg["seeds"]))
    methods = [m.strip() for m in cfg["methods"].split(",") if m.strip()]
    t_all = time.time()

    for target in ec.VEHICLES:
        client_names = [v for v in ec.VEHICLES if v != target]
        srcs = []
        for v in client_names:
            names = [(v, f) for f in ["normal"] + families]
            srcs.append(ec.source_view(
                groups, names, cfg["train_per_group"], cfg["eval_per_group"]
            ))
        # Global feature scaling: pooled *training-client* windows only.
        Xcat = np.concatenate([s["tr"]["X"] for s in srcs])
        mu, sd = feature_stats(Xcat)
        del Xcat
        clients = []
        for s in srcs:
            v = _client_view(s, mu, sd, cfg)
            tr_t = tensors(v["tr"])
            va_t = tensors(v["va"])
            clients.append({"tr": tr_t, "va": va_t, "va_t": va_t})
        tgt_names = [(target, f) for f in ["normal"] + families]
        tgt = ec.target_view(groups, tgt_names, cfg["target_per_group"])
        tgt_view = _target_view(tgt, mu, sd, cfg)
        Xva, Ava, yva = _pool_val(clients)
        tt = tensors(tgt_view)
        task_id = f"test={ec.SHORT[target]}|family=all"

        for method in methods:
            for seed in seeds:
                key = ("fed", task_id, method, seed)
                if key in done:
                    continue
                torch.manual_seed(seed)
                np.random.seed(seed)
                model = build_model("gcn", n_ids=cfg["n_ids"] + 1)
                t0 = time.time()
                fedavg(
                    model, clients, rounds=cfg["rounds"],
                    local_epochs=cfg["local_epochs"], lr=cfg["lr"],
                    bs=cfg["bs"], pos_weight=cfg["pos_weight"],
                    prox_mu=cfg["prox_mu"] if method.startswith("fedprox") else 0.0,
                    adv_eps=cfg["eps_train"] if method.endswith("_at") else 0.0,
                )
                train_s = time.time() - t0
                val_logits = predict_logits(model, Xva, Ava)
                idx = (ec._balanced_index(yva, seed)
                       if cfg["calib"] == "balanced"
                       else np.arange(len(yva)))
                temperature = fit_temperature(val_logits[idx], yva[idx])
                thr = best_threshold(
                    yva[idx], calibrated_prob(val_logits[idx], temperature)
                )
                m = ec.evaluate(model, tgt_view, temperature, thr, cfg)
                row = {
                    "protocol": "fed", "task_id": task_id,
                    "test_vehicle": target, "test_family": "all",
                    "method": method, "seed": seed,
                    "n_clients": len(clients),
                    "n_test": m["n"], "test_pos_frac": m["pos_frac"],
                    "auc": m["auc"], "f1_src": m["f1_src"],
                    "f1_oracle": m["f1_oracle"],
                    "precision_src": m["precision_src"],
                    "recall_src": m["recall_src"],
                    "ece": m["ece"], "ece_bal": m["ece_bal"],
                    "ece_raw": m["ece_raw"], "thr_src": m["thr_src"],
                    "gen_gap": float("nan"),
                    "train_s": train_s, "params": param_count(model),
                }
                for eps in cfg["eps_eval"]:
                    tag = f"{int(round(eps * 100)):03d}"
                    for name in ("fgsm", "pgd"):
                        row[f"auc_{name}_{tag}"] = m[f"auc_{name}_{tag}"]
                        row[f"asr_{name}_{tag}"] = m[f"asr_{name}_{tag}"]
                    row[f"rob_gap_{tag}"] = m["auc"] - m[f"auc_pgd_{tag}"]
                ec._append(raw, row)
                done.add(key)
                print(f"  {task_id:26s} {method:9s} s{seed} "
                      f"AUC={row['auc']:.4f} PGD={row['auc_pgd_010']:.4f} "
                      f"train={train_s:.0f}s")
        print(f"[fold] {target} done ({time.time() - t_all:.0f}s total)")

    print(f"[done] {time.time() - t_all:.0f}s -> {raw}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="RQ3 federated coupling experiment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--data", default="data/raw/ctt")
    ap.add_argument("--cache", default="cache_ctt")
    ap.add_argument("--out", default="results_coupling")
    ap.add_argument("--families", default=",".join(ec.MAIN_FAMILIES))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--pos-weight", type=float, default=5.0)
    ap.add_argument("--prox-mu", type=float, default=0.01)
    ap.add_argument("--calib", default="prior",
                    choices=["prior", "balanced"],
                    help="class-balance the pooled client val before fitting "
                         "temperature and threshold")
    ap.add_argument("--n-ids", type=int, default=128,
                    help="per-vehicle ID vocabulary size (CT&T needs >=99)")
    ap.add_argument("--win", type=float, default=0.2)
    ap.add_argument("--stride", type=float, default=0.1)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--clip", type=float, default=10.0)
    ap.add_argument("--win-per-group", type=int, default=800)
    ap.add_argument("--files-per-group", type=int, default=3)
    ap.add_argument("--vocab-files", type=int, default=0,
                    help="benign recordings used to build the ID vocabulary "
                         "(0 = all attack-free recordings)")
    ap.add_argument("--train-per-group", type=int, default=0)
    ap.add_argument("--eval-per-group", type=int, default=80)
    ap.add_argument("--target-per-group", type=int, default=200)
    ap.add_argument("--eps-train", type=float, default=0.10)
    ap.add_argument("--eps-eval", default="0.05,0.10,0.20")
    ap.add_argument("--pgd-steps", type=int, default=5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    args.eps_eval = [float(x) for x in args.eps_eval.split(",") if x.strip()]
    if args.quick:
        args.seeds = min(args.seeds, 1)
        args.rounds = min(args.rounds, 3)
        args.win_per_group = min(args.win_per_group, 300)
        args.methods = "fedavg,fedprox"
    return args


def main(argv=None):
    run(vars(parse_args(argv)))


if __name__ == "__main__":
    main()
