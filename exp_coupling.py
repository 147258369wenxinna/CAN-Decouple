"""W2 main experiment: generalization-robustness coupling on can-train-and-test.

Protocols
    lovo     train 3 vehicles x all families, test the 4th vehicle x all families
    loafo    within one vehicle, train 6 attack families, test the 7th
    coupled  train 3 vehicles x 6 families, test the 4th vehicle x the 7th
             (the paper's 4 x 7 = 28 main tasks)

Factors
    method   erm | dann | erm_at | dann_at
             (DANN = gradient-reversal domain head; *_at = FGSM adversarial
             training with eps=--eps-train)

Design choices that matter for validity
    * one ID vocabulary per *vehicle*, built from its benign frames only;
    * source-only normalisation (target never informs mu/sd);
    * windows never straddle recordings (load_ctt stacks with a 1 s gap);
    * source train/val/test splits are contiguous by time within each group;
      because 0.2 s windows overlap by 0.1 s, --boundary-purge drops windows
      that straddle a split boundary (sensitivity check, not the default);
    * every run is appended to raw.csv immediately and skipped on restart.

Examples
    python3 exp_coupling.py --protocol lovo --methods erm --seeds 1 \
        --win-per-group 300 --epochs 15            # Gate 0 smoke
    python3 exp_coupling.py --protocol coupled --methods erm,dann,erm_at,dann_at \
        --seeds 5 --win-per-group 800 --epochs 30  # full main matrix
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import time

import numpy as np
import torch

from can_synth import ATTACK_TYPES
from features import (
    apply_id_vocab,
    build_windows,
    feature_stats,
    id_vocab,
    normalize,
    purge_split_boundaries,
    time_split,
    topk_adjacency,
)
from metrics import asr, balanced_ece, ece
from model import build_model, param_count
from train import (
    _auc,
    best_threshold,
    best_threshold_quantile,
    binary_metrics,
    calibrated_prob,
    fgsm,
    fit_temperature,
    pgd,
    predict_logits,
    predict_prob,
    set_device,
    tensors,
    train_model,
)

import load_real

torch.set_num_threads(8)

VEHICLES = [
    "2011-chevrolet-impala",
    "2011-chevrolet-traverse",
    "2016-chevrolet-silverado",
    "2017-subaru-forester",
]
SHORT = {v: v.split("-")[-1] for v in VEHICLES}

# The seven families used by the 4x7=28 coupling grid.  `combined` is a
# mixture and `systematic` is not in the manual's first-version scope; both can
# be enabled with --families.
MAIN_FAMILIES = ["dos", "fuzzy", "rpm", "gear", "speed", "interval", "standstill"]
FAMILY_DIR = {
    "normal": ["attack-free"],
    "dos": ["DoS-attacks"],
    "fuzzy": ["fuzzing-attacks"],
    "rpm": ["rpm-attacks"],
    "gear": ["gear-attacks"],
    "speed": ["speed-attacks"],
    "interval": ["interval-attacks"],
    "standstill": ["standstill-attacks"],
    "combined": ["combined-attacks"],
}
METHODS = ("erm", "dann", "erm_at", "dann_at")


# --------------------------------------------------------------------------- #
# Window cache
# --------------------------------------------------------------------------- #
def _files_for(root: str, vehicle: str, family: str, max_files: int) -> list[str]:
    files = []
    for sub in FAMILY_DIR[family]:
        files += sorted(glob.glob(os.path.join(root, vehicle, sub, "*.csv")))
    return files[:max_files] if max_files > 0 else files


def _stamp(files: list[str]) -> str:
    parts = []
    for p in files:
        st = os.stat(p)
        parts.append(f"{os.path.basename(p)}:{st.st_size}")
    return "|".join(parts)


def vehicle_vocab(root: str, vehicle: str, cfg: dict) -> dict[int, int]:
    """Frequency-rank vocabulary from this vehicle's benign frames."""
    os.makedirs(cfg["cache"], exist_ok=True)
    path = os.path.join(cfg["cache"], f"vocab_{vehicle}_n{cfg['n_ids']}.json")
    files = _files_for(root, vehicle, "normal", cfg["vocab_files"])
    stamp = _stamp(files)
    if os.path.exists(path):
        with open(path) as f:
            obj = json.load(f)
        if obj.get("stamp") == stamp:
            return {int(k): v for k, v in obj["vocab"].items()}
    ids = []
    for p in files:
        d = load_real.load("ctt", root=root, files=[p])
        ids.append(d["ids"][d["labels"] == 0])
    ids = np.concatenate(ids)
    vocab = id_vocab(ids, n_ids=cfg["n_ids"])
    with open(path, "w") as f:
        json.dump({"stamp": stamp, "vocab": {str(k): v for k, v in vocab.items()}}, f)
    return vocab


def _vocab_sig(vocab: dict[int, int]) -> str:
    """Short fingerprint so window caches follow vocabulary changes."""
    payload = json.dumps(sorted((int(k), int(v)) for k, v in vocab.items()))
    return hashlib.md5(payload.encode()).hexdigest()[:12]


def _cache_name(vehicle: str, family: str, cfg: dict) -> str:
    return (
        f"{vehicle}__{family}__n{cfg['n_ids']}_w{cfg['win']}_s{cfg['stride']}"
        f"_cap{cfg['win_per_group']}_f{cfg['files_per_group']}.npz"
    )


def group_windows(root: str, vehicle: str, family: str, cfg: dict,
                  vocab: dict[int, int] | None = None) -> dict:
    """Build (and cache) windows for one vehicle x family recording group."""
    path = os.path.join(cfg["cache"], _cache_name(vehicle, family, cfg))
    files = _files_for(root, vehicle, family, cfg["files_per_group"])
    stamp = _stamp(files)
    if vocab is None:
        vocab = vehicle_vocab(root, vehicle, cfg)
    vsig = _vocab_sig(vocab)
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        if (str(z["stamp"]) == stamp and "vstamp" in z.files
                and str(z["vstamp"]) == vsig):
            return {k: z[k] for k in ("X", "A", "y", "at", "ts")}
    d = load_real.load("ctt", root=root, files=files)
    ids = apply_id_vocab(d["ids"], vocab, n_ids=cfg["n_ids"])
    X, A, y, at, ts = build_windows(
        d["ts"], ids, d["payload"], d["labels"],
        win=cfg["win"], stride=cfg["stride"], n_ids=cfg["n_ids"],
        max_windows=cfg["win_per_group"],
    )
    out = dict(X=X, A=A, y=y, at=at, ts=ts,
               stamp=np.array(stamp), vstamp=np.array(vsig))
    np.savez_compressed(path, **out)
    out.pop("stamp")
    return out


def get_groups(root: str, families: list[str], cfg: dict) -> dict:
    groups, t0 = {}, time.time()
    for v in VEHICLES:
        vocab = vehicle_vocab(root, v, cfg)
        for fam in ["normal"] + families:
            t = time.time()
            groups[(v, fam)] = group_windows(root, v, fam, cfg, vocab)
            w = groups[(v, fam)]
            print(f"  group {SHORT[v]:9s} {fam:11s} n={len(w['y']):>5d} "
                  f"pos={w['y'].mean():.3f} ({time.time() - t:.1f}s)")
    print(f"[groups] {len(groups)} groups in {time.time() - t0:.0f}s")
    return groups


# --------------------------------------------------------------------------- #
# Task assembly
# --------------------------------------------------------------------------- #
def _stack(parts: list[dict]) -> dict:
    keys = ("X", "A", "y", "at", "ts", "dom")
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def _take(w: dict, idx, dom: int) -> dict:
    return {
        "X": w["X"][idx], "A": w["A"][idx], "y": w["y"][idx],
        "at": w["at"][idx], "ts": w["ts"][idx],
        "dom": np.full(len(idx), dom, dtype=np.int64),
    }


def source_view(groups: dict, names: list[tuple], train_per_group: int,
                eval_per_group: int, boundary_purge: bool = False,
                win: float = 0.2) -> dict:
    """Per-group time split; returns train/val/source-test stacks.

    `dom` is the *vehicle* index (DANN must not be told which attack family a
    window came from).  Caps are per group, not global, so a long benign
    recording cannot crowd out the attack families.

    With ``boundary_purge``, windows whose 0.2 s span crosses a split boundary
    are dropped from the earlier split (sensitivity check; default off).
    """
    vehicles = sorted({v for v, _ in names})
    vdom = {v: i for i, v in enumerate(vehicles)}
    tr, va, te = [], [], []
    for v, fam in names:
        w = groups[(v, fam)]
        dom = vdom[v]
        i_tr, i_va, i_te = time_split(w["ts"])
        if boundary_purge:
            i_tr, i_va, i_te = purge_split_boundaries(
                w["ts"], i_tr, i_va, i_te, win
            )
        for parts, idx, cap in (
            (tr, i_tr, train_per_group),
            (va, i_va, eval_per_group),
            (te, i_te, eval_per_group),
        ):
            if cap and len(idx) > cap:
                idx = idx[np.unique(
                    np.linspace(0, len(idx) - 1, cap).astype(int)
                )]
            parts.append(_take(w, idx, dom))
    return {key: _stack(parts) for key, parts in
            (("tr", tr), ("va", va), ("te", te))}


def target_view(groups: dict, names: list[tuple], per_group: int) -> dict:
    parts = []
    for dom, (v, fam) in enumerate(names):
        w = groups[(v, fam)]
        idx = np.arange(len(w["y"]))
        if per_group and len(idx) > per_group:
            idx = np.unique(np.linspace(0, len(idx) - 1, per_group).astype(int))
        parts.append(_take(w, idx, dom))
    return _stack(parts)


def build_tasks(protocol: str, families: list[str]) -> list[dict]:
    tasks = []
    if protocol == "coupled":
        for v in VEHICLES:
            src_v = [x for x in VEHICLES if x != v]
            for fam in families:
                src_f = [f for f in families if f != fam]
                tasks.append({
                    "task_id": f"test={SHORT[v]}|family={fam}",
                    "protocol": protocol, "test_vehicle": v, "test_family": fam,
                    "src": [(sv, f) for sv in src_v for f in ["normal"] + src_f],
                    "tgt": [(v, "normal"), (v, fam)],
                })
    elif protocol == "lovo":
        for v in VEHICLES:
            src_v = [x for x in VEHICLES if x != v]
            tasks.append({
                "task_id": f"test={SHORT[v]}|family=all",
                "protocol": protocol, "test_vehicle": v, "test_family": "all",
                "src": [(sv, f) for sv in src_v for f in ["normal"] + families],
                "tgt": [(v, f) for f in ["normal"] + families],
            })
    elif protocol == "loafo":
        for v in VEHICLES:
            for fam in families:
                tasks.append({
                    "task_id": f"vehicle={SHORT[v]}|family={fam}",
                    "protocol": protocol, "test_vehicle": v, "test_family": fam,
                    "src": [(v, f) for f in ["normal"] + families if f != fam],
                    "tgt": [(v, "normal"), (v, fam)],
                })
    else:
        raise ValueError(protocol)
    return tasks


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
def _method_flags(method: str, cfg: dict) -> tuple[float, float]:
    return (
        cfg["eps_train"] if method.endswith("_at") else 0.0,
        cfg["dann_lambda"] if method.startswith("dann") else 0.0,
    )


def train_task(src: dict, task: dict, method: str, seed: int, cfg: dict,
               n_domains: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model("gcn", n_domains=n_domains, n_ids=cfg["n_ids"] + 1)
    adv_eps, dann_lambda = _method_flags(method, cfg)
    tr, va = src["tr"], src["va"]
    t0 = time.time()
    train_model(
        model,
        tensors(tr), tensors(va),
        epochs=cfg["epochs"], lr=cfg["lr"], bs=cfg["bs"],
        pos_weight=cfg["pos_weight"], adv_eps=adv_eps,
        dann_lambda=dann_lambda,
        dom_tr=torch.from_numpy(tr["dom"]).long() if dann_lambda > 0 else None,
    )
    return model, time.time() - t0


def _prep(src: dict, tgt: dict, cfg: dict) -> tuple[dict, dict, float]:
    mu, sd = feature_stats(src["tr"]["X"])
    out = {}
    for name, d in (("src_tr", src["tr"]), ("src_va", src["va"]),
                    ("src_te", src["te"]), ("tgt", tgt)):
        X = normalize(d["X"], mu, sd)
        if cfg["clip"] > 0:
            X = np.clip(X, -cfg["clip"], cfg["clip"]).astype(np.float32)
        out[name] = dict(
            X=X, A=topk_adjacency(d["A"], cfg["topk"]),
            y=d["y"], at=d["at"], dom=d["dom"],
        )
    return out, mu, sd


def _balanced_index(y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Indices of a class-balanced subsample (no target labels involved)."""
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n = min(len(pos), len(neg))
    if n == 0:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    idx = np.r_[rng.choice(pos, n, replace=False),
                rng.choice(neg, n, replace=False)]
    return np.sort(idx)


def calibrate(model, val_view: dict, mode: str = "balanced",
              seed: int = 0) -> tuple[float, float]:
    """Fit a source-val temperature and pick the F1 threshold on it.

    mode="balanced" reweights the source validation set to 50/50 before
    fitting, so a threshold and temperature learned on an attack-heavy
    validation set do not inherit its class prior.  mode="prior" keeps the
    raw validation distribution.
    """
    logits = predict_logits(model, *tensors(val_view)[:2])
    y = np.asarray(val_view["y"])
    if mode == "balanced":
        idx = _balanced_index(y, seed)
        logits, y = logits[idx], y[idx]
    temperature = fit_temperature(logits, y)
    prob = calibrated_prob(logits, temperature)
    thr = best_threshold(y, prob)
    return temperature, thr


def evaluate(model, view: dict, temperature: float, thr: float,
             cfg: dict, return_scores: bool = False):
    X, A = tensors(view)[:2]
    y = view["y"]
    logits = predict_logits(model, X, A)
    prob = calibrated_prob(logits, temperature)
    m = binary_metrics(y, prob, thr)
    thr_oracle = best_threshold(y, prob)
    mo = binary_metrics(y, prob, thr_oracle)
    thr_oracle_q = best_threshold_quantile(y, logits)
    mq = binary_metrics(y, logits, thr_oracle_q)
    out = {
        # AUC is rank-based: use the margin, because float32 softmax
        # saturates and would collapse every score to exactly 1.0.
        "auc": _auc(y, logits), "f1_src": m["f1"],
        "precision_src": m["precision"], "recall_src": m["recall"],
        "f1_oracle": mo["f1"], "thr_oracle": thr_oracle,
        "f1_oracle_q": mq["f1"], "thr_oracle_q": thr_oracle_q,
        "score_min": float(np.min(prob)), "score_max": float(np.max(prob)),
        "ece": ece(y, prob),
        "ece_bal": balanced_ece(y, prob),
        "ece_raw": ece(y, calibrated_prob(logits, 1.0)),
        "logit_mean": float(np.mean(logits)),
        "logit_std": float(np.std(logits)),
        "n": int(len(y)), "pos_frac": float(y.mean()),
        "thr_src": float(thr), "temperature": float(temperature),
    }
    sigma = feature_sigma(X)
    loss_fn = torch.nn.CrossEntropyLoss()
    yt = torch.from_numpy(y).long().to(X.device)
    for eps in cfg["eps_eval"]:
        tag = f"{int(round(eps * 100)):03d}"
        for name, attack in (("fgsm", fgsm), ("pgd", pgd)):
            if name == "fgsm":
                Xa = attack(model, X, A, yt, eps, sigma, loss_fn)
            else:
                Xa = attack(model, X, A, yt, eps, sigma, loss_fn,
                            steps=cfg["pgd_steps"])
            logit_a = predict_logits(model, Xa, A)
            prob_a = calibrated_prob(logit_a, temperature)
            out[f"auc_{name}_{tag}"] = _auc(y, logit_a)
            out[f"asr_{name}_{tag}"] = asr(y, prob, prob_a, thr)
    if return_scores:
        return out, {"y": np.asarray(y), "prob": np.asarray(prob),
                     "logits": np.asarray(logits)}
    return out


def feature_sigma(X):
    s = X.reshape(-1, X.shape[-1]).std(0).clamp_min(1e-3)
    return s.view(1, 1, -1)


# --------------------------------------------------------------------------- #
# Main driver
# --------------------------------------------------------------------------- #
def _row_key(row: dict) -> tuple:
    return (row["protocol"], row["task_id"], row["method"], int(row["seed"]))


def _load_done(path: str) -> set:
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {_row_key(r) for r in csv.DictReader(f)}


def _append(path: str, row: dict) -> None:
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def run(cfg: dict) -> None:
    dev = set_device(cfg["device"])
    print(f"[device] {dev}")
    families = [f.strip() for f in cfg["families"].split(",") if f.strip()]
    bad = [f for f in families if f not in FAMILY_DIR or f == "normal"]
    if bad:
        raise SystemExit(f"unknown families: {bad}; choose from {MAIN_FAMILIES}")
    os.makedirs(cfg["cache"], exist_ok=True)
    os.makedirs(cfg["out"], exist_ok=True)

    groups = get_groups(cfg["data"], families, cfg)
    tasks = build_tasks(cfg["protocol"], families)
    print(f"[tasks] {cfg['protocol']}: {len(tasks)} tasks")

    raw = os.path.join(cfg["out"], "raw.csv")
    done = _load_done(raw)
    seeds = list(range(cfg["seed0"], cfg["seed0"] + cfg["seeds"]))
    methods = [m.strip() for m in cfg["methods"].split(",") if m.strip()]
    total = len(tasks) * len(methods) * len(seeds)
    planned = {
        (t["protocol"], t["task_id"], m, s)
        for t in tasks for m in methods for s in seeds
    }
    print(f"[plan] {total} runs ({len(done & planned)} already done), "
          f"methods={methods} seeds={seeds}")

    t_all, n_done = time.time(), 0
    for task in tasks:
        src_names = task["src"]
        tgt_names = task["tgt"]
        src = source_view(groups, src_names, cfg["train_per_group"],
                          cfg["eval_per_group"],
                          boundary_purge=cfg["boundary_purge"],
                          win=cfg["win"])
        tgt = target_view(groups, tgt_names, cfg["target_per_group"])
        views, _, _ = _prep(src, tgt, cfg)
        n_domains = len({v for v, _ in src_names})
        st = {k: tensors(views[f"src_{k}"]) for k in ("tr", "va", "te")}
        tt = tensors(views["tgt"])
        yva = st["va"][2].cpu().numpy()

        for method in methods:
            for seed in seeds:
                key = (task["protocol"], task["task_id"], method, seed)
                n_done += 1
                if key in done:
                    continue
                model, train_s = train_task(src, task, method, seed, cfg, n_domains)
                temperature, thr = calibrate(
                    model, views["src_va"], cfg["calib"], seed
                )
                src_te = evaluate(model, views["src_te"], temperature, thr, cfg)
                tgt_m, scores = evaluate(
                    model, views["tgt"], temperature, thr, cfg,
                    return_scores=True,
                )
                row = {
                    "protocol": task["protocol"], "task_id": task["task_id"],
                    "test_vehicle": task["test_vehicle"],
                    "test_family": task["test_family"],
                    "method": method, "seed": seed,
                    "n_train": int(len(st["tr"][2])), "n_val": int(len(yva)),
                    "n_test": tgt_m["n"], "test_pos_frac": tgt_m["pos_frac"],
                    "auc_src": src_te["auc"], "f1_src_src": src_te["f1_src"],
                    "auc": tgt_m["auc"], "f1_src": tgt_m["f1_src"],
                    "f1_oracle": tgt_m["f1_oracle"],
                    "f1_oracle_q": tgt_m["f1_oracle_q"],
                    "thr_oracle": tgt_m["thr_oracle"],
                    "thr_oracle_q": tgt_m["thr_oracle_q"],
                    "score_min": tgt_m["score_min"],
                    "score_max": tgt_m["score_max"],
                    "precision_src": tgt_m["precision_src"],
                    "recall_src": tgt_m["recall_src"],
                    "ece": tgt_m["ece"], "ece_bal": tgt_m["ece_bal"],
                    "ece_raw": tgt_m["ece_raw"],
                    "thr_src": tgt_m["thr_src"],
                    "temperature": tgt_m["temperature"],
                    "logit_std": tgt_m["logit_std"],
                    "gen_gap": src_te["auc"] - tgt_m["auc"],
                    "train_s": train_s, "params": param_count(model),
                }
                if cfg["dump_scores"]:
                    sdir = os.path.join(cfg["out"], "scores")
                    os.makedirs(sdir, exist_ok=True)
                    fname = (f"{task['protocol']}__{task['task_id']}__"
                             f"{method}__s{seed}.npz")
                    np.savez_compressed(os.path.join(sdir, fname), **scores)
                for eps in cfg["eps_eval"]:
                    tag = f"{int(round(eps * 100)):03d}"
                    for name in ("fgsm", "pgd"):
                        row[f"auc_{name}_{tag}"] = tgt_m[f"auc_{name}_{tag}"]
                        row[f"asr_{name}_{tag}"] = tgt_m[f"asr_{name}_{tag}"]
                    row[f"rob_gap_{tag}"] = (
                        tgt_m["auc"] - tgt_m[f"auc_pgd_{tag}"]
                    )
                _append(raw, row)
                done.add(key)
                eta = (time.time() - t_all) / max(n_done, 1) * (total - n_done)
                print(f"  [{n_done:>3d}/{total}] {task['task_id']:28s} "
                      f"{method:8s} s{seed} AUC={row['auc']:.4f} "
                      f"F1@src={row['f1_src']:.4f} ECE={row['ece']:.3f} "
                      f"train={train_s:.0f}s ETA={eta / 60:.0f}min")

    print(f"[done] {time.time() - t_all:.0f}s -> {raw}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="W2 coupling experiment on can-train-and-test",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--data", default="data/raw/ctt")
    ap.add_argument("--cache", default="cache_ctt")
    ap.add_argument("--out", default="results_coupling")
    ap.add_argument("--protocol", default="coupled",
                    choices=["lovo", "loafo", "coupled"])
    ap.add_argument("--families", default=",".join(MAIN_FAMILIES))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--pos-weight", type=float, default=5.0)
    ap.add_argument("--n-ids", type=int, default=128,
                    help="per-vehicle ID vocabulary size (CT&T needs >=99)")
    ap.add_argument("--win", type=float, default=0.2)
    ap.add_argument("--stride", type=float, default=0.1)
    ap.add_argument("--boundary-purge", action="store_true",
                    help="drop windows that straddle source train/val/test "
                         "boundaries (C12 sensitivity check; default off)")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--clip", type=float, default=10.0)
    ap.add_argument("--win-per-group", type=int, default=800,
                    help="cap windows per vehicle x family group")
    ap.add_argument("--files-per-group", type=int, default=3,
                    help="CSV recordings per group (0 = all)")
    ap.add_argument("--vocab-files", type=int, default=0,
                    help="benign recordings used to build the ID vocabulary "
                         "(0 = all attack-free recordings)")
    ap.add_argument("--train-per-group", type=int, default=0,
                    help="cap source-train windows per group (0 = all)")
    ap.add_argument("--eval-per-group", type=int, default=80,
                    help="windows per group kept for the source val/test")
    ap.add_argument("--target-per-group", type=int, default=200,
                    help="windows per group kept for target evaluation")
    ap.add_argument("--eps-train", type=float, default=0.10)
    ap.add_argument("--eps-eval", default="0.05,0.10,0.20")
    ap.add_argument("--pgd-steps", type=int, default=5)
    ap.add_argument("--dann-lambda", type=float, default=0.10)
    ap.add_argument("--calib", default="prior",
                    choices=["prior", "balanced"],
                    help="'prior' = standard temperature scaling on the raw "
                         "source val; 'balanced' = class-balance it first "
                         "(ablation for prior shift)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dump-scores", action="store_true",
                    help="save target y/prob/logits per run under out/scores/ "
                         "(C13 F1@oracle quantile diagnostic)")
    ap.add_argument("--quick", action="store_true",
                    help="1 seed, 8 epochs, 300 windows/group")
    args = ap.parse_args(argv)
    args.eps_eval = [float(x) for x in args.eps_eval.split(",") if x.strip()]
    unknown = [m for m in args.methods.split(",") if m.strip() not in METHODS]
    if unknown:
        ap.error(f"unknown methods: {unknown}; choose from {METHODS}")
    if args.quick:
        args.seeds = min(args.seeds, 1)
        args.epochs = min(args.epochs, 8)
        args.win_per_group = min(args.win_per_group, 300)
    return args


def main(argv=None):
    run(vars(parse_args(argv)))


if __name__ == "__main__":
    main()
