"""Training, evaluation, adversarial attacks and FedAvg for the CAN pilot."""

import copy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from can_synth import ATTACK_TYPES
from features import N_FEAT
from model import grad_reverse

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "8")))

# --------------------------------------------------------------------------- #
# Device
# --------------------------------------------------------------------------- #
_DEVICE = torch.device("cpu")


def set_device(spec="auto"):
    """Resolve 'auto' / 'cpu' / 'cuda' / 'cuda:0' and remember it."""
    global _DEVICE
    if spec == "auto":
        spec = "cuda" if torch.cuda.is_available() else "cpu"
    _DEVICE = torch.device(spec)
    return _DEVICE


def device():
    return _DEVICE


# --------------------------------------------------------------------------- #
# Tensors
# --------------------------------------------------------------------------- #
def tensors(d, idx=None):
    if idx is None:
        idx = np.arange(len(d["y"]))
    return (
        torch.from_numpy(d["X"][idx]).float().to(_DEVICE),
        torch.from_numpy(d["A"][idx]).float().to(_DEVICE),
        torch.from_numpy(d["y"][idx]).long().to(_DEVICE),
        torch.from_numpy(d["at"][idx]).long().to(_DEVICE),
    )


def feature_sigma(X):
    s = X.reshape(-1, X.shape[-1]).std(0).clamp_min(1e-3)
    return s.view(1, 1, -1)


# --------------------------------------------------------------------------- #
# Attacks (feature space)
# --------------------------------------------------------------------------- #
def fgsm(model, X, A, y, eps, sigma, loss_fn):
    X = X.detach().clone().requires_grad_(True)
    loss = loss_fn(model(X, A)[0], y)
    g = torch.autograd.grad(loss, X)[0]
    return (X + eps * sigma * g.sign()).detach()


def pgd(model, X, A, y, eps, sigma, loss_fn, steps=5):
    X0 = X.detach().clone()
    X = X0.clone()
    for _ in range(steps):
        X.requires_grad_(True)
        loss = loss_fn(model(X, A)[0], y)
        g = torch.autograd.grad(loss, X)[0]
        X = (X + (eps / 2.0) * sigma * g.sign()).detach()
        X = torch.min(torch.max(X, X0 - eps * sigma), X0 + eps * sigma).detach()
    return X


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _auc(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p)
    ranks = np.empty(len(p), dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks for ties
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def binary_metrics(y, prob, thr=0.5):
    y = np.asarray(y)
    pred = (np.asarray(prob) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    acc = (tp + tn) / max(len(y), 1)
    return {
        "f1": float(f1), "precision": float(prec), "recall": float(rec),
        "accuracy": float(acc), "auc": _auc(y, prob),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "thr": float(thr),
    }


def best_threshold(y, prob, lo=0.05, hi=0.95, steps=91):
    best, best_f1 = 0.5, -1.0
    for t in np.linspace(lo, hi, steps):
        f1 = binary_metrics(y, prob, t)["f1"]
        if f1 > best_f1:
            best, best_f1 = float(t), f1
    return best


def best_threshold_quantile(y, score, lo=0.01, hi=0.99, steps=99):
    """Oracle threshold on a target-score quantile grid (C13 diagnostic).

    The fixed 0.05--0.95 probability grid fails when the calibrated
    probabilities saturate: every target score can sit above 0.95 (or at
    exactly 1.0 in float32), so no grid point separates the classes even
    though the ranking is near-perfect.  This grid places the candidate
    thresholds at the lo--hi quantiles of the *target scores*, which adapts
    to the score range.  Pass margin logits, not probabilities: temperature
    scaling is monotone, so logit thresholds are equivalent to probability
    thresholds without the float32 saturation.  It is still an oracle (it
    uses target labels) and is reported only as a diagnostic upper bound.
    """
    s = np.asarray(score, dtype=np.float64)
    qs = np.quantile(s, np.linspace(lo, hi, steps))
    # Unique thresholds, plus the two extremes, so ties do not waste points.
    cand = np.unique(np.concatenate(([-np.inf, np.inf], qs)))
    best, best_f1 = float(cand[0]), -1.0
    for t in cand:
        f1 = binary_metrics(y, s, t)["f1"]
        if f1 > best_f1:
            best, best_f1 = float(t), f1
    return best


def predict_prob(model, X, A, batch=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            logits, _ = model(X[i:i + batch], A[i:i + batch])
            out.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def predict_logits(model, X, A, batch=256):
    """Return the binary margin logit(p=1) - logit(p=0).

    CAN models are often extremely over-confident, so float32 softmax
    saturates to exactly 1.0 and destroys the ranking.  AUC and adversarial
    scores must therefore be computed on the margin, not the probability.
    """
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            logits, _ = model(X[i:i + batch], A[i:i + batch])
            out.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
    return np.concatenate(out)


def fit_temperature(logits, y, lo=-1.0, hi=3.0, steps=161):
    """Post-hoc temperature T minimising BCE on held-out source logits."""
    m = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    best_t, best_nll = 1.0, np.inf
    for lt in np.linspace(lo, hi, steps):
        t = 10.0 ** lt
        z = m / t
        nll = np.mean(np.logaddexp(0.0, z) - y * z)
        if nll < best_nll:
            best_t, best_nll = t, nll
    return float(best_t)


def calibrated_prob(logits, temperature):
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def evaluate(model, X, A, y, at=None, thr=None):
    prob = predict_prob(model, X, A)
    if thr is None:
        thr = best_threshold(y, prob)
    m = binary_metrics(y, prob, thr)
    m["prob"] = prob
    if at is not None:
        per = {}
        pred = (prob >= thr).astype(int)
        for a in range(1, len(ATTACK_TYPES)):
            sel = at.cpu().numpy() == a
            per[ATTACK_TYPES[a]] = float(pred[sel].mean()) if sel.any() else None
        m["per_attack_recall"] = per
    return m


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_model(model, tr, va, epochs=30, lr=1e-3, bs=64, pos_weight=5.0,
                adv_eps=0.0, dann_lambda=0.0, dom_tr=None, patience=6,
                log=False, prox_mu=0.0, prox_ref=None):
    Xtr, Atr, ytr, _ = tr
    Xva, Ava, yva, _ = va
    model.to(_DEVICE)
    sigma = feature_sigma(Xtr)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, pos_weight], device=_DEVICE)
    )

    best_auc, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(ytr), device=ytr.device)
        for i in range(0, len(ytr), bs):
            idx = perm[i:i + bs]
            Xb, Ab, yb = Xtr[idx], Atr[idx], ytr[idx]
            if adv_eps > 0:
                Xb = fgsm(model, Xb, Ab, yb, adv_eps, sigma, loss_fn)
            logits, g = model(Xb, Ab)
            loss = loss_fn(logits, yb)
            if dann_lambda > 0 and dom_tr is not None and model.dom is not None:
                db = dom_tr[idx]
                dom_logits = model.dom(grad_reverse(g, dann_lambda))
                loss = loss + 0.5 * F.cross_entropy(dom_logits, db)
            if prox_mu > 0 and prox_ref is not None:
                prox = [
                    (p - prox_ref[name].to(p.device)).pow(2).sum()
                    for name, p in model.named_parameters()
                    if name in prox_ref and p.requires_grad
                ]
                if prox:
                    loss = loss + 0.5 * prox_mu * torch.stack(prox).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()

        va_logit = predict_logits(model, Xva, Ava)
        va_auc = _auc(yva.cpu().numpy(), va_logit)
        if va_auc > best_auc:
            best_auc = va_auc
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
        if log and (ep % 5 == 0 or ep == epochs - 1):
            print(f"    ep{ep:02d} val_auc={va_auc:.4f}")
        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


# --------------------------------------------------------------------------- #
# Federated averaging
# --------------------------------------------------------------------------- #
def _avg_state(states, weights):
    total = float(sum(weights))
    out = {}
    for k in states[0].keys():
        acc = None
        for sd, w in zip(states, weights):
            v = sd[k].float() * (w / total)
            acc = v if acc is None else acc + v
        out[k] = acc
    return out


def fedavg(global_model, clients, rounds=15, local_epochs=2, lr=1e-3, bs=64,
           pos_weight=5.0, dann_lambda=0.0, log=False, prox_mu=0.0,
           adv_eps=0.0):
    """clients: list of dicts with tensors (X, A, y, at) and a val set.

    `prox_mu > 0` turns FedAvg into FedProx (the proximal term pulls each
    client toward the round's global weights).
    """
    for r in range(rounds):
        states, weights = [], []
        ref = {k: v.detach().clone() for k, v in global_model.state_dict().items()}
        for ci, c in enumerate(clients):
            local = copy.deepcopy(global_model)
            dom = torch.full(
                (len(c["tr"][2]),), ci, dtype=torch.long, device=_DEVICE
            )
            train_model(
                local, c["tr"], c["va"], epochs=local_epochs, lr=lr, bs=bs,
                pos_weight=pos_weight, dann_lambda=dann_lambda,
                dom_tr=dom if dann_lambda > 0 else None, patience=99,
                prox_mu=prox_mu, prox_ref=ref if prox_mu > 0 else None,
                adv_eps=adv_eps,
            )
            states.append(local.state_dict())
            weights.append(len(c["tr"][2]))
        global_model.load_state_dict(_avg_state(states, weights))
        if log and (r % 5 == 0 or r == rounds - 1):
            print(f"    round {r:02d}")
    return global_model.to(_DEVICE)
