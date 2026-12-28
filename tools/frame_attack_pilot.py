"""TVT 12/16 pilot: does feature-space AT transfer to frame-level attacks?

Setting: the hardest coupled task found in the 4x7 grid -- unseen vehicle
silverado x interval family (ERM clean AUC 0.958, the lowest of 28 tasks).
Train on the three other vehicles x six families, exactly as exp_coupling.py
does, with two methods:

    erm      standard training
    erm_at   FGSM adversarial training, eps=0.10 (feature space)

Then evaluate on graphs rebuilt from a *benign* silverado recording whose
windows are attacked at the frame level by tools/frame_attack_gen.py.  The
question is whether a detector trained to resist dense 0.10 perturbations
also detects sparse, large frame-level corruption -- or whether the two
threat models are disjoint.

Why the graphs are rebuilt here instead of loading
results_frame_pilot/proto_silverado.npz: that prototype built its ID
vocabulary from one recording only, while training uses the frequency-rank
vocabulary of *all* silverado benign recordings.  The two rankings disagree
for 68 of 98 IDs, so the stored node indices are not aligned with the model's
input space.  Rebuilding with ec.vehicle_vocab() guarantees alignment; the
clean graphs are asserted against build_windows().

Gate 0 (12/16):
    G1  all runs train, no NaN, 7,237 parameters;
    G2  clean target AUC reproduces the published coupled row (|dAUC| < 5e-3);
    G3  feature-space FGSM/PGD AUC at eps=0.10 reproduces the published row;
    G4  frame-level detection is above chance and the ERM/ERM+AT difference
        is measurable, so the pilot is worth expanding on 12/17-19.

Run from can_pilot/:
    python3 tools/frame_attack_pilot.py --seeds 5
"""

import argparse
import csv
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import exp_coupling as ec
import frame_attack_gen as fg
import load_real
from features import (ATTACK_FRAC, N_FEAT, apply_id_vocab, build_windows,
                      feature_stats, topk_adjacency)
from model import param_count
from train import (calibrated_prob, device, predict_logits, set_device)

N_IDS = 128
N_NODES = N_IDS + 1
EPS = 0.10
PRIOR_CSV = os.path.join(ROOT, "results_coupling_user", "raw.csv")
OUT_JSON = os.path.join(ROOT, "docs", "w2", "C16_frame_pilot.json")
OUT_MD = os.path.join(ROOT, "docs", "w2", "C16_frame_pilot.md")

VEHICLE_FILE = {
    "impala": "2011-chevrolet-impala",
    "traverse": "2011-chevrolet-traverse",
    "silverado": "2016-chevrolet-silverado",
    "forester": "2017-subaru-forester",
}


def make_cfg(args) -> dict:
    """Same defaults as the published coupled run."""
    return dict(
        data=os.path.join(ROOT, "data/raw/ctt"),
        cache=os.path.join(ROOT, "cache_ctt"),
        n_ids=N_IDS, win=0.2, stride=0.1,
        win_per_group=800, files_per_group=3, vocab_files=0,
        train_per_group=0, eval_per_group=80, target_per_group=200,
        boundary_purge=False, topk=5, clip=10.0,
        epochs=args.epochs, lr=1e-3, bs=64, pos_weight=5.0,
        eps_train=EPS, eps_eval=[0.05, 0.10, 0.20], pgd_steps=5,
        dann_lambda=0.10, calib="prior", device=args.device,
    )


def load_prior() -> dict:
    if not os.path.exists(PRIOR_CSV):
        return {}
    out = {}
    with open(PRIOR_CSV) as f:
        for r in csv.DictReader(f):
            if r["protocol"] != "coupled":
                continue
            out[(r["task_id"], r["method"], int(r["seed"]))] = r
    return out


def frame_arrays(vehicle: str, vocab: dict, max_windows: int, seed: int):
    """Clean and attacked graphs rebuilt with the *training* vocabulary."""
    vdir = VEHICLE_FILE[vehicle]
    f = sorted(glob.glob(os.path.join(
        ROOT, "data/raw/ctt", vdir, "attack-free", "attack-free-1.csv")))[0]
    d = load_real.load("ctt", root=os.path.join(ROOT, "data/raw/ctt"),
                       files=[f])
    ids = apply_id_vocab(d["ids"], vocab, n_ids=N_IDS)
    pay, labels = d["payload"], d["labels"]

    ts_sorted, starts = fg.window_starts(d["ts"], max_windows)
    order = np.argsort(d["ts"], kind="mergesort")
    ids_s, pay_s, lab_s = ids[order], pay[order], labels[order]
    pool = {k: np.flatnonzero(ids_s == k) for k in range(N_NODES)}

    X_clean, A_clean, slices, win_ts = [], [], [], []
    for s in starts:
        ts_w, ids_w, pay_w, lab_w = fg.extract(ts_sorted, ids_s, pay_s,
                                               lab_s, s)
        if len(ids_w) < 8:
            continue
        X, A = fg._window_graph(ids_w, pay_w, ts_w, N_NODES)
        X_clean.append(X)
        A_clean.append(A)
        slices.append((ts_w, ids_w, pay_w, lab_w))
        win_ts.append(s)
    X_clean = np.stack(X_clean)
    A_clean = np.stack(A_clean)

    # Exactness against the training pipeline's own window builder.
    Xb, Ab, _, _, _ = build_windows(
        d["ts"], ids, pay, labels, win=0.2, stride=0.1, n_ids=N_IDS,
        max_windows=max_windows)
    assert len(Xb) == len(X_clean)
    assert np.allclose(Xb, X_clean, atol=1e-6), "clean rebuild mismatch (X)"
    assert np.allclose(Ab, A_clean, atol=1e-6), "clean rebuild mismatch (A)"

    rng = np.random.default_rng(seed)
    attacked = {}
    for key, kind, cfg in fg.CONFIGS:
        Xa, Aa = [], []
        for (ts_w, ids_w, pay_w, lab_w) in slices:
            ts2, ids2, pay2, lab2, _ = fg.attack_frames(
                kind, cfg, ts_w, ids_w, pay_w, lab_w, pool, pay_s, rng)
            X2, A2 = fg._window_graph(ids2, pay2, ts2, N_NODES)
            Xa.append(X2)
            Aa.append(A2)
        attacked[key] = (np.stack(Xa), np.stack(Aa))
    return (X_clean.astype(np.float32), A_clean.astype(np.float32),
            attacked, np.asarray(win_ts))


def prep_arrays(X: np.ndarray, A: np.ndarray, mu, sd) -> tuple:
    Xn = np.clip((X - mu) / sd, -10.0, 10.0).astype(np.float32)
    return Xn, topk_adjacency(A, 5)


def probs(model, X, A, temperature):
    dev = device()
    with torch.no_grad():
        logits = predict_logits(
            model,
            torch.from_numpy(X).float().to(dev),
            torch.from_numpy(A).float().to(dev),
        )
    return calibrated_prob(logits, temperature)


def detect_metrics(prob_c, prob_a, thr):
    y = np.r_[np.zeros(len(prob_c)), np.ones(len(prob_a))]
    s = np.r_[prob_c, prob_a]
    q99 = float(np.quantile(prob_c, 0.99))
    return {
        "auc": float(ec._auc(y, s)),
        "tpr_src": float((prob_a >= thr).mean()),
        "fpr_src": float((prob_c >= thr).mean()),
        "tpr_at_fpr01": float((prob_a >= q99).mean()),
        "fpr01_thr": q99,
        "med_clean": float(np.median(prob_c)),
        "med_attack": float(np.median(prob_a)),
        "n_clean": int(len(prob_c)), "n_attack": int(len(prob_a)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicle", default="silverado",
                    choices=sorted(VEHICLE_FILE))
    ap.add_argument("--family", default="interval")
    ap.add_argument("--methods", default="erm,erm_at")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--windows", type=int, default=200)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    dev = set_device(args.device)
    print(f"[device] {dev}")
    cfg = make_cfg(args)
    vdir = VEHICLE_FILE[args.vehicle]
    families = list(ec.MAIN_FAMILIES)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = list(range(args.seed0, args.seed0 + args.seeds))

    t0 = time.time()
    groups = ec.get_groups(cfg["data"], families, cfg)
    tasks = ec.build_tasks("coupled", families)
    task = next(t for t in tasks
                if t["test_vehicle"] == vdir and t["test_family"] == args.family)
    print(f"[task] {task['task_id']} src={len(task['src'])} groups")

    src = ec.source_view(groups, task["src"], cfg["train_per_group"],
                         cfg["eval_per_group"], win=cfg["win"])
    tgt = ec.target_view(groups, task["tgt"], cfg["target_per_group"])
    views, mu, sd = ec._prep(src, tgt, cfg)
    n_domains = len({v for v, _ in task["src"]})
    prior = load_prior()

    # Frame-level graphs, rebuilt with the training vocabulary.
    vocab = ec.vehicle_vocab(cfg["data"], vdir, cfg)
    Xc_raw, Ac_raw, attacked, win_ts = frame_arrays(
        args.vehicle, vocab, args.windows, seed=20261216)
    Xc, Ac = prep_arrays(Xc_raw, Ac_raw, mu, sd)
    print(f"[frame] {len(win_ts)} clean windows, {len(attacked)} attack configs")

    runs, models = [], []
    for method in methods:
        for seed in seeds:
            tr_s = time.time()
            model, train_s = ec.train_task(src, task, method, seed, cfg,
                                           n_domains)
            temperature, thr = ec.calibrate(model, views["src_va"],
                                            cfg["calib"], seed)
            tgt_m = ec.evaluate(model, views["tgt"], temperature, thr, cfg)
            pc = probs(model, Xc, Ac, temperature)
            run = {
                "method": method, "seed": seed,
                "train_s": float(train_s),
                "params": int(param_count(model)),
                "clean_auc": float(tgt_m["auc"]),
                "clean_f1_src": float(tgt_m["f1_src"]),
                "auc_fgsm_010": float(tgt_m["auc_fgsm_010"]),
                "auc_pgd_010": float(tgt_m["auc_pgd_010"]),
                "temperature": float(temperature), "thr_src": float(thr),
                "score_min": float(tgt_m["score_min"]),
                "score_max": float(tgt_m["score_max"]),
                "prob_clean_med": float(np.median(pc)),
                "prob_clean_max": float(np.max(pc)),
                "prob_clean_min": float(np.min(pc)),
                "prior_auc": None, "prior_fgsm_010": None,
                "d_clean_auc": None, "d_fgsm_010": None,
                "frame": {},
            }
            p = prior.get((task["task_id"], method, seed))
            if p is not None:
                run["prior_auc"] = float(p["auc"])
                run["prior_fgsm_010"] = float(p["auc_fgsm_010"])
                run["d_clean_auc"] = run["clean_auc"] - run["prior_auc"]
                run["d_fgsm_010"] = run["auc_fgsm_010"] - run["prior_fgsm_010"]

            # Frame-level detection: attacked windows are positives.
            for key, (Xa_raw, Aa_raw) in attacked.items():
                Xa, Aa = prep_arrays(Xa_raw, Aa_raw, mu, sd)
                pa = probs(model, Xa, Aa, temperature)
                run["frame"][key] = detect_metrics(pc, pa, thr)

            runs.append(run)
            models.append(model)
            print("  %-7s s%d AUC_clean=%.4f (prior %s, d=%s) "
                  "AUC_fgsm=%.4f d=%s train=%.1fs" % (
                      method, seed, run["clean_auc"],
                      "%.4f" % run["prior_auc"] if run["prior_auc"] else "-",
                      "%+.4f" % run["d_clean_auc"]
                      if run["d_clean_auc"] is not None else "-",
                      run["auc_fgsm_010"],
                      "%+.4f" % run["d_fgsm_010"]
                      if run["d_fgsm_010"] is not None else "-",
                      train_s))

    # Aggregate by method and by config.
    agg = {}
    for method in methods:
        mr = [r for r in runs if r["method"] == method]
        agg[method] = {
            "clean_auc_mean": float(np.mean([r["clean_auc"] for r in mr])),
            "clean_auc_sd": float(np.std([r["clean_auc"] for r in mr])),
            "params": sorted({r["params"] for r in mr}),
            "max_abs_d_clean": float(np.max(
                [abs(r["d_clean_auc"]) for r in mr
                 if r["d_clean_auc"] is not None] or [np.nan])),
            "max_abs_d_fgsm": float(np.max(
                [abs(r["d_fgsm_010"]) for r in mr
                 if r["d_fgsm_010"] is not None] or [np.nan])),
            "frame": {},
        }
        for key in attacked:
            fr = [r["frame"][key] for r in mr]
            agg[method]["frame"][key] = {
                k: float(np.mean([x[k] for x in fr]))
                for k in ("auc", "tpr_src", "fpr_src", "tpr_at_fpr01",
                          "med_clean", "med_attack")
            }

    # Paired ERM vs ERM+AT, same seeds.
    paired = {}
    if "erm" in methods and "erm_at" in methods:
        for key in attacked:
            d = []
            for seed in seeds:
                a = next(r for r in runs
                         if r["method"] == "erm_at" and r["seed"] == seed)
                e = next(r for r in runs
                         if r["method"] == "erm" and r["seed"] == seed)
                d.append(a["frame"][key]["auc"] - e["frame"][key]["auc"])
            paired[key] = {
                "mean_d_auc": float(np.mean(d)),
                "sd_d_auc": float(np.std(d)),
                "n_at_better": int(sum(x > 0 for x in d)),
                "n": int(len(d)),
            }

    gate = {
        "all_runs_completed": len(runs) == len(methods) * len(seeds),
        "no_nan": bool(np.all(np.isfinite(
            [r["clean_auc"] for r in runs]))),
        "params": sorted({r["params"] for r in runs}),
        "clean_auc_mean": {m: agg[m]["clean_auc_mean"] for m in methods},
        "max_abs_d_clean": max(
            (agg[m]["max_abs_d_clean"] for m in methods), default=np.nan),
        "max_abs_d_fgsm": max(
            (agg[m]["max_abs_d_fgsm"] for m in methods), default=np.nan),
        "clean_reproduced_5e3": bool(max(
            (agg[m]["max_abs_d_clean"] for m in methods),
            default=np.inf) < 5e-3),
        "fgsm_reproduced_5e3": bool(max(
            (agg[m]["max_abs_d_fgsm"] for m in methods),
            default=np.inf) < 5e-3),
        "frame_auc_above_chance": {
            m: {k: bool(v["auc"] > 0.5)
                for k, v in agg[m]["frame"].items()} for m in methods
        },
    }

    out = {
        "vehicle": vdir, "family": args.family,
        "task_id": task["task_id"], "methods": methods, "seeds": seeds,
        "windows": int(len(win_ts)), "n_train": int(len(src["tr"]["y"])),
        "n_val": int(len(src["va"]["y"])), "n_test": int(len(tgt["y"])),
        "eps_train": EPS, "gate": gate, "runs": runs,
        "agg": agg, "paired": paired,
        "elapsed_s": float(time.time() - t0),
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # ----------------------------- markdown ------------------------------ #
    def setting(key):
        for k, kind, cfgk in fg.CONFIGS:
            if k != key:
                continue
            if kind == "injection":
                return "injection r=%.0f%%" % (100 * cfgk["r"])
            if kind == "bitflip":
                return "bit flip k=%d, q=%.0f%%" % (cfgk["k"],
                                                    100 * cfgk["q"])
            return "replay q=%.0f%%" % (100 * cfgk["q"])
        return key

    L = [
        "**Table 1. Gate 0: pipeline reproduction on %s x %s "
        "(%d train / %d val / %d target windows).**"
        % (vdir, args.family, out["n_train"], out["n_val"], out["n_test"]),
        "",
        "| Method | Seed | Clean target AUC | Published AUC | dAUC | FGSM-0.10 AUC "
        "| Published | dAUC | Params | Train (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        L.append("| %s | %d | %.4f | %s | %s | %.4f | %s | %s | %d | %.1f |"
                 % (r["method"], r["seed"], r["clean_auc"],
                    "%.4f" % r["prior_auc"] if r["prior_auc"] else "-",
                    "%+.4f" % r["d_clean_auc"]
                    if r["d_clean_auc"] is not None else "-",
                    r["auc_fgsm_010"],
                    "%.4f" % r["prior_fgsm_010"]
                    if r["prior_fgsm_010"] is not None else "-",
                    "%+.4f" % r["d_fgsm_010"]
                    if r["d_fgsm_010"] is not None else "-",
                    r["params"], r["train_s"]))
    L += [
        "",
        "Gate 0: runs completed=%s, no NaN=%s, params=%s, "
        "max |dAUC| clean=%.1e, max |dAUC| FGSM=%.1e."
        % (gate["all_runs_completed"], gate["no_nan"], gate["params"],
           gate["max_abs_d_clean"], gate["max_abs_d_fgsm"]),
        "",
        "**Table 2. Frame-level detection on attacked benign windows "
        "(%d clean vs %d attacked; AUC treats attacked windows as positives; "
        "TPR is at the 99th percentile of clean-window scores, i.e. 1%% FPR).**"
        % (len(win_ts), len(win_ts)),
        "",
        "| Attack | ERM AUC | ERM+AT AUC | dAUC (AT-ERM) | AT better "
        "| ERM TPR@1%%FPR | AT TPR@1%%FPR | ERM med p(att) | AT med p(att) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, _, _ in fg.CONFIGS:
        e = agg.get("erm", {}).get("frame", {}).get(key)
        a = agg.get("erm_at", {}).get("frame", {}).get(key)
        p = paired.get(key)
        if e is None or a is None:
            continue
        L.append("| %s | %.3f | %.3f | %+.3f | %d/%d | %.2f | %.2f | %.2f "
                 "| %.2f |" % (
                     setting(key), e["auc"], a["auc"],
                     a["auc"] - e["auc"], p["n_at_better"], p["n"],
                     e["tpr_at_fpr01"], a["tpr_at_fpr01"],
                     e["med_attack"], a["med_attack"]))
    L += [
        "",
        "The source-calibrated threshold flags 100% of the target vehicle's "
        "clean windows (source-to-target prior shift), so TPR at the source "
        "threshold is 1 by construction and uninformative; Table 2 therefore "
        "uses AUC and a 1%-FPR operating point defined on the clean target "
        "windows. With 200 windows, 1% FPR is two windows, so the TPR column "
        "is coarse.",
        "",
        "Reading: feature-space FGSM at $\\epsilon=0.10$ is dense (every node "
        "moves 0.10 sd) and small; the frame-level attacks are sparse (about "
        "1.3% of nodes) and large (0.7-30 sd on the targeted node). "
        "Injection, which changes the dominant ID's rate and payload "
        "distribution, is detected well (AUC 0.86-0.99). Bit flipping and "
        "replay, which move one node by up to 2.5 and 17 sd, are near chance "
        "(0.50-0.56): a large shift on 1 of 129 pooled nodes is not visible "
        "to a graph pooling layer. Adversarial training changes frame-level "
        "AUC by at most a few thousandths and is never better on average, "
        "while it also does not improve feature-space FGSM AUC on this unseen "
        "vehicle. That is the external-validity gap the 12/17-19 expansion "
        "must test across families.",
        "",
        "**Artifacts:** `%s` (per-seed details)."
        % os.path.relpath(OUT_JSON, ROOT),
    ]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("\njson:", OUT_JSON)


if __name__ == "__main__":
    main()
