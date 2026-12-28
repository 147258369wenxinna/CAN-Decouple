"""Calibration, attack-success and statistics utilities for the coupling study.

All functions are pure numpy/scipy and have no project-specific imports, so
they can be unit-tested in isolation.
"""
import numpy as np
from scipy import stats


def ece(y, prob, bins=10):
    """Expected Calibration Error with equal-width confidence bins.

    ECE = sum_b (n_b / n) * |acc(b) - conf(b)|.

    A perfect probabilistic classifier (prob in {0, 1} and prob == y) has
    ECE = 0; a confidently wrong classifier has ECE close to 1.
    """
    y = np.asarray(y).astype(int).ravel()
    prob = np.clip(np.asarray(prob, dtype=float).ravel(), 0.0, 1.0)
    if len(y) != len(prob):
        raise ValueError("y and prob must have the same length")
    if len(y) == 0:
        return float("nan")

    edges = np.linspace(0.0, 1.0, bins + 1)
    # Right-closed bins: (e_i, e_{i+1}], with the first bin including 0.
    idx = np.digitize(prob, edges[1:-1], right=True)
    total = 0.0
    for b in range(bins):
        mask = idx == b
        if not mask.any():
            continue
        conf = prob[mask].mean()
        acc = y[mask].mean()
        total += (mask.sum() / len(y)) * abs(acc - conf)
    return float(total)


def balanced_ece(y, prob, bins=10):
    """Class-balanced ECE: each class carries weight 0.5 regardless of prior.

    Plain ECE mixes two effects: miscalibration and test-set class prior.
    This variant reweights every sample by 1 / n_class so a 50/50 and an
    87.5/12.5 test set are comparable.  It equals the average of the
    positive-class and negative-class ECE contributions.
    """
    y = np.asarray(y).astype(int).ravel()
    prob = np.clip(np.asarray(prob, dtype=float).ravel(), 0.0, 1.0)
    if len(y) != len(prob):
        raise ValueError("y and prob must have the same length")
    if len(y) == 0:
        return float("nan")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return ece(y, prob, bins)

    weight = np.where(y == 1, 0.5 / n_pos, 0.5 / n_neg)
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.digitize(prob, edges[1:-1], right=True)
    total = 0.0
    for b in range(bins):
        mask = idx == b
        if not mask.any():
            continue
        w = weight[mask]
        wsum = w.sum()
        conf = float(np.sum(w * prob[mask]) / wsum)
        acc = float(np.sum(w * y[mask]) / wsum)
        total += wsum * abs(acc - conf)
    return float(total)


def asr(y, prob_clean, prob_adv, thr):
    """Attack success rate among attacks that were detected before attack.

    Denominator: attack windows (y == 1) with prob_clean >= thr.
    Numerator:   those whose prob_adv < thr (attack now evades detection).

    This is deliberately not "all attack windows": a window that was never
    detected cannot be made to "evade". State this in the paper.
    """
    y = np.asarray(y).astype(int).ravel()
    pc = np.asarray(prob_clean, dtype=float).ravel()
    pa = np.asarray(prob_adv, dtype=float).ravel()
    if not (len(y) == len(pc) == len(pa)):
        raise ValueError("y, prob_clean and prob_adv must align")
    detected = (y == 1) & (pc >= thr)
    if not detected.any():
        return float("nan")
    evaded = detected & (pa < thr)
    return float(evaded.sum() / detected.sum())


def bootstrap_ci(x, n=10000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for the mean. Returns (low, high)."""
    x = np.asarray(x, dtype=float).ravel()
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (float(lo), float(hi))


def paired_wilcoxon(a, b):
    """Two-sided paired Wilcoxon signed-rank test. Returns (stat, p)."""
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    diff = a - b
    if np.allclose(diff, 0.0):
        return (0.0, 1.0)
    res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return (float(res.statistic), float(res.pvalue))


def cliffs_delta(a, b):
    """Cliff's delta effect size in [-1, 1].

    delta = P(a > b) - P(a < b), estimated from all pairs.
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    # Direct pairwise count; sample sizes here are tiny (seeds / tasks).
    gt = 0
    lt = 0
    for x in a:
        gt += int(np.sum(x > b))
        lt += int(np.sum(x < b))
    return float((gt - lt) / (len(a) * len(b)))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, returned in the original order."""
    p = np.asarray(pvals, dtype=float).ravel()
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted
