"""C28 recording-disjoint sensitivity.

Advisor Major 6: the main source split cuts the stacked timeline, so train,
validation, calibration, and test windows can come from the same recording.
This script rebuilds each vehicle x family group *per recording* and assigns
whole recordings:

    source train   recordings 1-2
    source val     recording 3      (early stopping)
    source cal     first half of recording 4 (temperature + threshold)
    source test    second half of recording 4
    target eval    recording 4 of the target vehicle's normal and attack groups

The target vehicle is still held out entirely.  Everything else (vocabulary,
normalisation, model, attack) matches the main protocol.  Seed 0, 28 coupled
tasks x 4 methods = 112 runs.

Output: results_c28_recording/raw.csv
"""
from __future__ import annotations

import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import exp_coupling as ec
import load_real
from features import (apply_id_vocab, build_windows, feature_stats,
                      normalize, topk_adjacency)
from train import _auc, calibrated_prob, predict_logits, tensors

OUT = os.path.join("results", "revision", "recording_disjoint")
RAW = os.path.join(OUT, "raw.csv")
CACHE = os.path.join(OUT, "rec_cache")
MAX_PER_REC = 400


def rec_windows(path, vocab, cfg):
    # Parse each recording once and keep the window arrays on disk.  The full
    # dataset is 13 GB; without this cache every relaunch re-reads 14 CSVs per
    # task and cannot finish a single task between interruptions.
    key = "%s_n%d_w%.2f_s%.2f_c%d.npz" % (
        os.path.relpath(path, cfg["data"]).replace(os.sep, "__"),
        cfg["n_ids"], cfg["win"], cfg["stride"], MAX_PER_REC)
    cp = os.path.join(CACHE, key)
    if os.path.exists(cp):
        z = np.load(cp)
        return {k: z[k] for k in ("X", "A", "y", "at", "ts")}
    d = load_real.load("ctt", root=cfg["data"], files=[path])
    ids = apply_id_vocab(d["ids"], vocab, n_ids=cfg["n_ids"])
    X, A, y, at, ts = build_windows(
        d["ts"], ids, d["payload"], d["labels"],
        win=cfg["win"], stride=cfg["stride"], n_ids=cfg["n_ids"],
        max_windows=MAX_PER_REC,
    )
    os.makedirs(CACHE, exist_ok=True)
    # Unique temp name per process: two shards may build the same recording.
    tmp = "%s.%d.tmp.npz" % (cp, os.getpid())
    try:
        np.savez(tmp, X=X, A=A, y=y, at=at, ts=ts)
        os.replace(tmp, cp)
    except OSError:
        # Another process is writing/reading the same cache file; the cache is
        # an optimisation only, so keep going with the in-memory arrays.
        try:
            os.remove(tmp)
        except OSError:
            pass
    return dict(X=X, A=A, y=y, at=at, ts=ts)


def cap_idx(n, cap):
    idx = np.arange(n)
    if cap and n > cap:
        idx = idx[np.unique(np.linspace(0, n - 1, cap).astype(int))]
    return idx


def take(d, idx, dom):
    return {
        "X": d["X"][idx], "A": d["A"][idx], "y": d["y"][idx],
        "at": d["at"][idx], "ts": d["ts"][idx],
        "dom": np.full(len(idx), dom, dtype=np.int64),
    }


def stack(parts):
    return {k: np.concatenate([p[k] for p in parts])
            for k in ("X", "A", "y", "at", "ts", "dom")}


def prep(src, tgt, cfg):
    mu, sd = feature_stats(src["tr"]["X"])
    out = {}
    for name, d in (("src_tr", src["tr"]), ("src_va", src["va"]),
                    ("src_cal", src["cal"]), ("src_te", src["te"]),
                    ("tgt", tgt)):
        X = normalize(d["X"], mu, sd)
        if cfg["clip"] > 0:
            X = np.clip(X, -cfg["clip"], cfg["clip"]).astype(np.float32)
        out[name] = dict(X=X, A=topk_adjacency(d["A"], cfg["topk"]),
                         y=d["y"], at=d["at"], dom=d["dom"])
    return out


def append(row):
    os.makedirs(OUT, exist_ok=True)
    new = not os.path.exists(RAW)
    with open(RAW, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    cfg = vars(ec.parse_args([]))
    cfg["protocol"] = "coupled"
    cfg["seeds"] = 1
    cfg["methods"] = "erm,dann,erm_at,dann_at"
    cfg["eps_eval"] = [0.10]
    families = [f.strip() for f in cfg["families"].split(",") if f.strip()]
    tasks = ec.build_tasks("coupled", families)
    # Optional sharding: SHARD=k/n runs every n-th task and writes its own CSV.
    shard = os.environ.get("SHARD", "")
    global RAW
    if shard:
        k, n = (int(x) for x in shard.split("/"))
        tasks = tasks[k::n]
        RAW = os.path.join(OUT, "raw_shard%d.csv" % k)
    root = cfg["data"]

    # per-vehicle vocabulary (same rule as main: benign frames only)
    vocabs = {v: ec.vehicle_vocab(root, v, cfg) for v in ec.VEHICLES}
    rec_cache = {}

    def get_rec(v, fam, i):
        key = (v, fam, i)
        if key in rec_cache:
            return rec_cache[key]
        files = ec._files_for(root, v, fam, 0)
        if len(files) <= i:
            raise RuntimeError(f"need recording {i} for {v}/{fam}, have {len(files)}")
        d = rec_windows(files[i], vocabs[v], cfg)
        rec_cache[key] = d
        return d

    done = set()
    for path in [os.path.join(OUT, "raw.csv"), RAW]:
        if os.path.exists(path):
            with open(path) as f:
                for r in csv.DictReader(f):
                    done.add((r["task_id"], r["method"]))
    print(f"[plan] shard={shard or 'all'} {len(tasks) * 4} runs, "
          f"{len(done)} done", flush=True)

    t_all = time.time()
    for ti, task in enumerate(tasks):
        src_parts = {"tr": [], "va": [], "cal": [], "te": []}
        vdom = {v: i for i, v in enumerate(sorted({v for v, _ in task["src"]}))}
        rec_counts = {}
        for v, fam in task["src"]:
            dom = vdom[v]
            recs = [get_rec(v, fam, i) for i in range(4)]
            rec_counts[(v, fam)] = len(ec._files_for(root, v, fam, 0))
            # recordings 1-2 -> train; 3 -> val; 4 -> cal/test halves
            tr = stack([take(recs[0], np.arange(len(recs[0]["y"])), dom),
                        take(recs[1], np.arange(len(recs[1]["y"])), dom)])
            src_parts["tr"].append(take(tr, cap_idx(len(tr["y"]), 800), dom))
            src_parts["va"].append(take(recs[2], cap_idx(len(recs[2]["y"]), 80), dom))
            n4 = len(recs[3]["y"])
            half = max(n4 // 2, 1)
            src_parts["cal"].append(take(recs[3], cap_idx(half, 80), dom))
            src_parts["te"].append(
                take(recs[3], half + cap_idx(n4 - half, 80), dom))
        src = {k: stack(v) for k, v in src_parts.items()}

        # target: held-out vehicle, recording 4 of normal and of the held-out family
        tgt_parts = []
        for dom, fam in enumerate(["normal", task["test_family"]]):
            r = get_rec(task["test_vehicle"], fam, 3)
            tgt_parts.append(take(r, cap_idx(len(r["y"]), 200), dom))
        tgt = stack(tgt_parts)
        t_prep = time.time()
        views = prep(src, tgt, cfg)
        n_domains = len(vdom)
        print(f"[prep] {task['task_id']} n_tr={len(src['tr']['y'])} "
              f"n_tgt={len(tgt['y'])} {time.time() - t_prep:.1f}s", flush=True)

        for method in ["erm", "dann", "erm_at", "dann_at"]:
            if (task["task_id"], method) in done:
                continue
            t0 = time.time()
            print(f"[run] {task['task_id']} {method}", flush=True)
            model, train_s = ec.train_task(src, task, method, 0, cfg, n_domains)
            temperature, thr = ec.calibrate(model, views["src_cal"],
                                            cfg["calib"], 0)
            m = ec.evaluate(model, views["tgt"], temperature, thr, cfg)
            # source test AUC for gen_gap
            Xte, Ate = tensors(views["src_te"])[:2]
            auc_src = _auc(views["src_te"]["y"], predict_logits(model, Xte, Ate))
            row = {
                "task_id": task["task_id"],
                "test_vehicle": task["test_vehicle"],
                "test_family": task["test_family"],
                "method": method, "seed": 0,
                "auc_clean": m["auc"], "auc_src_test": auc_src,
                "gen_gap": auc_src - m["auc"],
                "f1_src": m["f1_src"], "ece": m["ece"],
                "auc_pgd_010": m["auc_pgd_010"],
                "asr_pgd_010": m["asr_pgd_010"],
                "n_train": len(src["tr"]["y"]), "n_val": len(src["va"]["y"]),
                "n_cal": len(src["cal"]["y"]), "n_test": len(tgt["y"]),
                "train_pos": float(src["tr"]["y"].mean()),
                "val_pos": float(src["va"]["y"].mean()),
                "cal_pos": float(src["cal"]["y"].mean()),
                "test_pos": float(tgt["y"].mean()),
                "n_source_groups": len(task["src"]),
                "thr_src": float(thr), "temperature": float(temperature),
                "train_s": round(time.time() - t0, 1),
            }
            append(row)
            done.add((task["task_id"], method))
            n_done = len(done)
            eta = (time.time() - t_all) / max(n_done, 1) * (112 - n_done)
            print(f"[{ti + 1:02d}/28 {method:8s}] {task['task_id']:26s} "
                  f"AUC={row['auc_clean']:.4f} PGD={row['auc_pgd_010']:.4f} "
                  f"ECE={row['ece']:.4f} train={train_s:.0f}s "
                  f"ETA={eta / 60:.0f}min", flush=True)

    print(f"[done] {time.time() - t_all:.0f}s -> {RAW}", flush=True)


if __name__ == "__main__":
    main()
