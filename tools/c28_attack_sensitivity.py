"""C28 attack sensitivity: PGD steps, random restarts, source vs target sigma.

Advisor Major 4 asks for (i) a comparable attack budget, (ii) a source-sigma /
target-sigma sensitivity, and (iii) a convergence check over steps and random
restarts.  This script retrains the four methods on the 28 coupled tasks for
seed 0 only (112 runs), then evaluates a fixed eps=0.10 (plus 0.20 for the
step sweep) with:

    pgd5_tgt       current protocol: 5 steps, no restart, target sigma
    pgd10_tgt      10 steps
    pgd20_tgt      20 steps
    pgd10_rs3     10 steps, 3 random starts, per-sample worst-case CE
    pgd10_srcsig  10 steps, sigma from normalised source-training features
    fgsm10_tgt    one-step control

Output: results_c28_attack/raw.csv (one row per task x method, wide format).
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
from train import _auc, calibrated_prob, predict_logits, tensors

OUT = os.path.join("results", "revision", "attack_budget")
RAW = os.path.join(OUT, "raw.csv")
EPS_LIST = (0.10, 0.20)


def sigma_of(X):
    s = X.reshape(-1, X.shape[-1]).std(0).clamp_min(1e-3)
    return s.view(1, 1, -1)


def pgd_run(model, X, A, y, eps, sigma, steps, random_start=False, seed=0):
    """PGD with optional random start; returns adversarial X."""
    if random_start:
        g = torch.Generator(device=X.device).manual_seed(seed)
        X0 = X + (torch.rand(X.shape, generator=g, device=X.device) * 2 - 1) \
            * eps * sigma
    else:
        X0 = X.detach().clone()
    Xa = X0.clone()
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(steps):
        Xa.requires_grad_(True)
        loss = loss_fn(model(Xa, A)[0], y)
        g = torch.autograd.grad(loss, Xa)[0]
        Xa = (Xa + (eps / 2.0) * sigma * g.sign()).detach()
        Xa = torch.min(torch.max(Xa, X0 - eps * sigma), X0 + eps * sigma).detach()
    return Xa


def pgd_restarts(model, X, A, y, eps, sigma, steps, restarts=3):
    """Per-sample worst-case CE across restarts (stronger than picking a run)."""
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
    best_X, best_loss = None, None
    for r in range(restarts):
        Xa = pgd_run(model, X, A, y, eps, sigma, steps,
                     random_start=True, seed=1000 + r)
        with torch.no_grad():
            loss = loss_fn(model(Xa, A)[0], y)
        if best_X is None:
            best_X, best_loss = Xa.clone(), loss.clone()
        else:
            take = loss > best_loss
            best_X[take] = Xa[take]
            best_loss[take] = loss[take]
    return best_X


def fgsm_run(model, X, A, y, eps, sigma):
    X = X.detach().clone().requires_grad_(True)
    loss = torch.nn.CrossEntropyLoss()(model(X, A)[0], y)
    g = torch.autograd.grad(loss, X)[0]
    return (X + eps * sigma * g.sign()).detach()


def metrics(y, logits_clean, logits_adv, temperature, thr):
    pc = calibrated_prob(logits_clean, temperature)
    pa = calibrated_prob(logits_adv, temperature)
    from metrics import asr
    auc = _auc(y, logits_adv)
    a = asr(y, pc, pa, thr)
    # fraction of *all* attack windows that flip (unconditional)
    clean_det = ((pc >= thr) & (y == 1))
    flip = clean_det & (pa < thr)
    full = float(flip.sum() / max(int((y == 1).sum()), 1))
    n_pos = int((y == 1).sum())
    n_det = int(clean_det.sum())
    return auc, a, full, n_pos, n_det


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
    cfg["seed0"] = 0
    cfg["seeds"] = 1
    cfg["methods"] = "erm,dann,erm_at,dann_at"
    cfg["eps_eval"] = [0.10]
    families = [f.strip() for f in cfg["families"].split(",") if f.strip()]
    groups = ec.get_groups(cfg["data"], families, cfg)
    tasks = ec.build_tasks("coupled", families)
    # Optional sharding: SHARD=k/n runs every n-th task and writes its own CSV.
    shard = os.environ.get("SHARD", "")
    global RAW
    if shard:
        k, n = (int(x) for x in shard.split("/"))
        tasks = tasks[k::n]
        RAW = os.path.join(OUT, "raw_shard%d.csv" % k)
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
        src = ec.source_view(groups, task["src"], cfg["train_per_group"],
                             cfg["eval_per_group"],
                             boundary_purge=cfg["boundary_purge"],
                             win=cfg["win"])
        tgt = ec.target_view(groups, task["tgt"], cfg["target_per_group"])
        views, _, _ = ec._prep(src, tgt, cfg)
        n_domains = len({v for v, _ in task["src"]})
        Xs = tensors(views["src_tr"])[0]
        sigma_src = sigma_of(Xs)
        Xt, At, yt, _ = tensors(views["tgt"])
        sigma_tgt = sigma_of(Xt)
        y_np = views["tgt"]["y"]
        for method in ["erm", "dann", "erm_at", "dann_at"]:
            if (task["task_id"], method) in done:
                continue
            t0 = time.time()
            model, train_s = ec.train_task(src, task, method, 0, cfg, n_domains)
            temperature, thr = ec.calibrate(model, views["src_va"],
                                            cfg["calib"], 0)
            with torch.no_grad():
                logits_clean = predict_logits(model, Xt, At)
            row = {
                "task_id": task["task_id"],
                "test_vehicle": task["test_vehicle"],
                "test_family": task["test_family"],
                "method": method, "seed": 0,
                "auc_clean": _auc(y_np, logits_clean),
                "ece": ec.ece(y_np, calibrated_prob(logits_clean, temperature)),
                "thr_src": float(thr), "temperature": float(temperature),
                "n_attack": int((y_np == 1).sum()),
                "train_s": round(time.time() - t0, 1),
            }
            scores = {
                "y": y_np,
                "prob_clean": calibrated_prob(logits_clean, temperature),
                "thr": np.array([thr], dtype=np.float32),
                "temperature": np.array([temperature], dtype=np.float32),
            }
            # step sweep at both budgets, target sigma
            for eps in EPS_LIST:
                tag = f"{int(round(eps * 100)):03d}"
                for steps in (5, 10, 20):
                    Xa = pgd_run(model, Xt, At, yt, eps, sigma_tgt, steps)
                    with torch.no_grad():
                        la = predict_logits(model, Xa, At)
                    auc, a, full, n_pos, n_det = metrics(
                        y_np, logits_clean, la, temperature, thr)
                    row[f"auc_pgd{steps}_{tag}"] = auc
                    row[f"asr_pgd{steps}_{tag}"] = a
                    row[f"fullasr_pgd{steps}_{tag}"] = full
                    row[f"ndet_pgd{steps}_{tag}"] = n_det
                    if abs(eps - 0.10) < 1e-9 and steps in (5, 10):
                        scores[f"prob_pgd{steps}"] = calibrated_prob(
                            la, temperature)
                # random restarts at eps=0.10 only
                if abs(eps - 0.10) < 1e-9:
                    Xa = pgd_restarts(model, Xt, At, yt, eps, sigma_tgt, 10)
                    with torch.no_grad():
                        la = predict_logits(model, Xa, At)
                    auc, a, full, n_pos, n_det = metrics(
                        y_np, logits_clean, la, temperature, thr)
                    scores["prob_pgd10rs3"] = calibrated_prob(la, temperature)
                    row["auc_pgd10rs3_010"] = auc
                    row["asr_pgd10rs3_010"] = a
                    row["fullasr_pgd10rs3_010"] = full
                    # source sigma at the same eps and steps
                    Xa = pgd_run(model, Xt, At, yt, eps, sigma_src, 10)
                    with torch.no_grad():
                        la = predict_logits(model, Xa, At)
                    auc, a, full, n_pos, n_det = metrics(
                        y_np, logits_clean, la, temperature, thr)
                    scores["prob_pgd10src"] = calibrated_prob(la, temperature)
                    row["auc_pgd10src_010"] = auc
                    row["asr_pgd10src_010"] = a
                    row["fullasr_pgd10src_010"] = full
                    Xa = fgsm_run(model, Xt, At, yt, eps, sigma_tgt)
                    with torch.no_grad():
                        la = predict_logits(model, Xa, At)
                    auc, a, full, n_pos, n_det = metrics(
                        y_np, logits_clean, la, temperature, thr)
                    scores["prob_fgsm"] = calibrated_prob(la, temperature)
                    row["auc_fgsm_010"] = auc
                    row["asr_fgsm_010"] = a
                    row["fullasr_fgsm_010"] = full
            os.makedirs(os.path.join(OUT, "scores"), exist_ok=True)
            np.savez_compressed(
                os.path.join(OUT, "scores",
                             task["task_id"].replace("=", "_").replace("|", "_")
                             + f"__{method}.npz"), **scores)
            append(row)
            n_done = len(done) + 1
            done.add((task["task_id"], method))
            eta = (time.time() - t_all) / max(n_done, 1) * (112 - n_done)
            print(f"[{ti + 1:02d}/28 {method:8s}] {task['task_id']:26s} "
                  f"AUC={row['auc_clean']:.4f} "
                  f"PGD10={row['auc_pgd10_010']:.4f} "
                  f"RS3={row['auc_pgd10rs3_010']:.4f} "
                  f"srcS={row['auc_pgd10src_010']:.4f} "
                  f"train={train_s:.0f}s ETA={eta / 60:.0f}min", flush=True)

    print(f"[done] {time.time() - t_all:.0f}s -> {RAW}", flush=True)


if __name__ == "__main__":
    main()
