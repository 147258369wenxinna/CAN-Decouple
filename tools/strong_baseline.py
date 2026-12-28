"""TVT 12/21-23: residual-GAT capacity control on a 4x4 task subset.

Question: is the paper's clean/robustness ordering specific to the residual
GCN's fixed top-k aggregation?  We replace only the aggregation with 4-head
attention (gat_model.ResidualGAT, +3.5% parameters) and rerun the coupled
protocol on four held-out families x four test vehicles, ERM only, two seeds.

This is a subset check, not a new main table: 16 tasks, one method, two
seeds.  It is reported as exploratory and paired at the task level against
the GCN seed rows in results_coupling_user/raw.csv.

Run from can_pilot/:
    python3 -u tools/strong_baseline.py --seeds 2 --epochs 30
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import exp_coupling as ec
import frame_attack_pilot as fp
from gat_model import ResidualGAT
from model import build_model, param_count
from train import set_device, tensors, train_model

OUT_JSON = os.path.join(ROOT, "docs", "w2", "C16_strong_baseline.json")
OUT_MD = os.path.join(ROOT, "docs", "w2", "C16_strong_baseline.md")
RAW = os.path.join(ROOT, "results_coupling_user", "raw.csv")

VEHICLES = ["2011-chevrolet-impala", "2011-chevrolet-traverse",
            "2016-chevrolet-silverado", "2017-subaru-forester"]
FAMILIES = ["interval", "fuzzy", "standstill", "dos"]
SHORT = {"2011-chevrolet-impala": "impala",
         "2011-chevrolet-traverse": "traverse",
         "2016-chevrolet-silverado": "silverado",
         "2017-subaru-forester": "forester"}


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    out = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        out[i] = running
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0, help="smoke-test first N tasks")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    dev = set_device(args.device)
    print(f"[device] {dev}")
    cfg = fp.make_cfg(args)
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    t0 = time.time()

    groups = ec.get_groups(cfg["data"], list(ec.MAIN_FAMILIES), cfg)
    all_tasks = ec.build_tasks("coupled", list(ec.MAIN_FAMILIES))
    selected = [t for t in all_tasks
                if t["test_vehicle"] in VEHICLES and t["test_family"] in FAMILIES]
    if args.limit:
        selected = selected[:args.limit]
    print(f"[grid] {len(selected)} tasks x {len(seeds)} seeds")

    rows = []
    for n, task in enumerate(selected, 1):
        src = ec.source_view(groups, task["src"], cfg["train_per_group"],
                             cfg["eval_per_group"], win=cfg["win"])
        tgt = ec.target_view(groups, task["tgt"], cfg["target_per_group"])
        views, mu, sd = ec._prep(src, tgt, cfg)
        n_domains = len({v for v, _ in task["src"]})
        for seed in seeds:
            tt = time.time()
            model = ResidualGAT(n_domains=n_domains, n_ids=cfg["n_ids"] + 1)
            torch_seed(seed)
            train_model(model, tensors(src["tr"]), tensors(src["va"]),
                        epochs=cfg["epochs"], lr=cfg["lr"], bs=cfg["bs"],
                        pos_weight=cfg["pos_weight"])
            temperature, thr = ec.calibrate(model, views["src_va"],
                                            cfg["calib"], seed)
            m = ec.evaluate(model, views["tgt"], temperature, thr, cfg)
            rows.append({
                "task_id": task["task_id"], "model": "gat",
                "test_vehicle": SHORT[task["test_vehicle"]],
                "test_family": task["test_family"], "method": "erm",
                "seed": seed, "params": int(param_count(model)),
                "train_s": time.time() - tt,
                "auc": m["auc"], "auc_fgsm_005": m["auc_fgsm_005"],
                "auc_fgsm_010": m["auc_fgsm_010"],
                "auc_fgsm_020": m["auc_fgsm_020"],
                "auc_pgd_010": m["auc_pgd_010"],
                "ece": m["ece"],
            })
        r = [x for x in rows if x["task_id"] == task["task_id"]]
        print(f"[{n}/{len(selected)}] {SHORT[task['test_vehicle']]}/"
              f"{task['test_family']} clean {np.mean([x['auc'] for x in r]):.4f} "
              f"({np.mean([x['train_s'] for x in r]):.0f}s/model)")

    # GCN reference: same tasks/method/seeds from the main run.
    ref = pd.read_csv(RAW)
    ref = ref[(ref.protocol == "coupled") & (ref.method == "erm")
              & (ref.seed.isin(seeds))]
    ref_map = {(r.task_id, r.seed): r for r in ref.itertuples()}

    gcn = []
    missing = []
    for row in rows:
        k = (row["task_id"], row["seed"])
        if k not in ref_map:
            missing.append(k)
            continue
        r = ref_map[k]
        gcn.append({
            "task_id": row["task_id"], "model": "gcn",
            "test_vehicle": row["test_vehicle"],
            "test_family": row["test_family"], "method": "erm",
            "seed": row["seed"], "params": int(r.params),
            "auc": float(r.auc),
            "auc_fgsm_005": float(r.auc_fgsm_005),
            "auc_fgsm_010": float(r.auc_fgsm_010),
            "auc_fgsm_020": float(r.auc_fgsm_020),
            "auc_pgd_010": float(r.auc_pgd_010),
            "ece": float(r.ece),
        })
    if missing:
        print("[warn] no GCN reference for", missing)

    # Task-level seed-averaged comparison.
    tasks = sorted({r["task_id"] for r in rows})
    metrics = ["auc", "auc_fgsm_010", "auc_pgd_010", "ece"]
    contrasts = []
    for met in metrics:
        d = []
        for t in tasks:
            a = np.mean([r[met] for r in rows if r["task_id"] == t])
            b = np.mean([r[met] for r in gcn if r["task_id"] == t])
            d.append(a - b)
        d = np.array(d)
        p = float(wilcoxon(d, alternative="two-sided", method="exact").pvalue)
        contrasts.append({"metric": met, "mean_delta": float(d.mean()),
                          "median_delta": float(np.median(d)),
                          "n_better": int((d > 0).sum()), "n": len(d),
                          "p_raw": p})
    adj = holm([c["p_raw"] for c in contrasts])
    for c, pa in zip(contrasts, adj):
        c["p_holm"] = float(pa)

    def mean(rs, met, **cond):
        v = [r[met] for r in rs
             if all(r[k] == val for k, val in cond.items())]
        return float(np.mean(v)) if v else float("nan")

    out = {
        "seeds": seeds, "n_tasks": len(tasks), "epochs": cfg["epochs"],
        "families": FAMILIES, "vehicles": [SHORT[v] for v in VEHICLES],
        "gat_params": int(rows[0]["params"]), "gcn_params": int(gcn[0]["params"]),
        "rows": rows, "gcn_rows": gcn, "contrasts": contrasts,
        "elapsed_s": float(time.time() - t0),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    L = [
        "**Table 1. GAT capacity control vs the paper's GCN "
        "(coupled, ERM, %d seeds, mean over %d tasks).**" % (len(seeds), len(tasks)),
        "",
        "| Model | Params | Clean AUC | FGSM-0.10 AUC | PGD-0.10 AUC | ECE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, rs in (("GCN (main run)", gcn), ("Residual GAT", rows)):
        L.append("| %s | %d | %.4f | %.4f | %.4f | %.4f |" % (
            name, int(rs[0]["params"]),
            np.mean([r["auc"] for r in rs]),
            np.mean([r["auc_fgsm_010"] for r in rs]),
            np.mean([r["auc_pgd_010"] for r in rs]),
            np.mean([r["ece"] for r in rs])))

    L += [
        "",
        "**Table 2. Clean AUC by held-out family and by test vehicle.**",
        "",
        "| Group | GCN | GAT | GCN FGSM-0.10 | GAT FGSM-0.10 |",
        "|---|---:|---:|---:|---:|",
    ]
    for fam in FAMILIES:
        L.append("| family %s | %.4f | %.4f | %.4f | %.4f |" % (
            fam, mean(gcn, "auc", test_family=fam),
            mean(rows, "auc", test_family=fam),
            mean(gcn, "auc_fgsm_010", test_family=fam),
            mean(rows, "auc_fgsm_010", test_family=fam)))
    for v in [SHORT[x] for x in VEHICLES]:
        L.append("| vehicle %s | %.4f | %.4f | %.4f | %.4f |" % (
            v, mean(gcn, "auc", test_vehicle=v), mean(rows, "auc", test_vehicle=v),
            mean(gcn, "auc_fgsm_010", test_vehicle=v),
            mean(rows, "auc_fgsm_010", test_vehicle=v)))

    L += [
        "",
        "**Table 3. Paired task-level contrasts (GAT $-$ GCN, seed-averaged; "
        "exact Wilcoxon, Holm across four metrics).**",
        "",
        "| Metric | Mean delta | Median delta | GAT better | p (raw) | p (Holm) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c in contrasts:
        L.append("| %s | %+.4f | %+.4f | %d/%d | %.4f | %.4f |" % (
            c["metric"], c["mean_delta"], c["median_delta"],
            c["n_better"], c["n"], c["p_raw"], c["p_holm"]))

    d_clean = contrasts[0]["mean_delta"]
    d_fgsm = contrasts[1]["mean_delta"]
    d_pgd = contrasts[2]["mean_delta"]
    L += [
        "",
        "Parameters: GCN %d, GAT %d (+%.1f%%), so the comparison is a "
        "capacity-matched operator swap, not a larger model."
        % (out["gcn_params"], out["gat_params"],
           100 * (out["gat_params"] / out["gcn_params"] - 1)),
        "",
        "Reading. This subset is exploratory: one method (ERM), %d seeds, "
        "%d tasks. If GAT reproduces the GCN's clean ordering and its "
        "robustness gap, the paper's conclusions are about the feature space "
        "and protocol, not about one aggregation operator. If GAT is "
        "systematically better or worse, the manuscript must say so and "
        "qualify the architecture-specific claims. The seed-0 diagnostic "
        "rerun already showed that retraining alone moves coupled AUC in the "
        "third decimal, so only differences larger than that are meaningful "
        "here." % (len(seeds), len(tasks)),
        "",
        "**Artifacts:** `%s` (per-task rows for both models)."
        % os.path.relpath(OUT_JSON, ROOT),
    ]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("\njson:", OUT_JSON)


def torch_seed(seed):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)


if __name__ == "__main__":
    main()
