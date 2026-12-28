#!/usr/bin/env python3
"""Reproduce the coupled-protocol statistics reported in Tables II-III.

Input: the per-run CSV (protocol=coupled: 28 tasks x 4 methods x 5 seeds).
The script averages seeds within each task, then reports

  1. the six clean-AUC pairwise contrasts with a two-one-sided-test (TOST)
     equivalence test at delta = 0.005 and the corresponding 90% CI;
  2. the method x condition interaction, i.e. (PGD contrast - clean contrast)
     on the same tasks, with a 10,000-draw percentile bootstrap CI and a
     two-sided Wilcoxon signed-rank test;
  3. the 2x2 factorial decomposition (AT main effect, DANN main effect,
     AT x DANN interaction) for clean AUC, PGD AUC, ECE, and ASR.

Example:
  python analysis/table3_stats.py --raw results/main/raw_coupled_lovo_loafo.csv
"""
import argparse
import itertools

import numpy as np
import pandas as pd
from scipy import stats

METHODS = ["erm", "erm_at", "dann", "dann_at"]
LABEL = {"erm": "ERM", "erm_at": "ERM+AT", "dann": "DANN", "dann_at": "DANN+AT"}
METRICS = [("auc", "clean AUC"), ("auc_pgd_010", "PGD AUC"),
           ("ece", "ECE"), ("asr_pgd_010", "ASR")]
# Contrasts oriented as in the paper (positive = AT/DANN gain).
INTERACTION_PAIRS = [("erm_at", "erm"), ("dann_at", "dann"),
                     ("dann_at", "erm"), ("dann", "erm"),
                     ("dann_at", "erm_at"), ("erm_at", "dann")]


def task_means(raw, metric):
    d = raw[raw["protocol"] == "coupled"]
    m = d.groupby(["task_id", "method"])[metric].mean().unstack()
    missing = [x for x in METHODS if x not in m.columns]
    if missing:
        raise SystemExit(f"missing methods in raw: {missing}")
    return m[METHODS].dropna()


def boot_ci(x, n=10000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    means = rng.choice(x, size=(n, x.size), replace=True).mean(axis=1)
    return np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])


def wilcoxon_p(x):
    return stats.wilcoxon(x, alternative="two-sided").pvalue


def tost(diff, delta):
    n = diff.size
    mean = diff.mean()
    se = diff.std(ddof=1) / np.sqrt(n)
    tq = stats.t.ppf(0.95, n - 1)
    lo90, hi90 = mean - tq * se, mean + tq * se
    p_lower = stats.t.sf((mean + delta) / se, n - 1)   # H0: mean <= -delta
    p_upper = stats.t.cdf((mean - delta) / se, n - 1)  # H0: mean >= +delta
    return mean, lo90, hi90, max(p_lower, p_upper)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="results/main/raw_coupled_lovo_loafo.csv")
    ap.add_argument("--delta", type=float, default=0.005)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    raw = pd.read_csv(args.raw)
    clean = task_means(raw, "auc")
    pgd = task_means(raw, "auc_pgd_010")
    n_seeds = raw[raw.protocol == "coupled"].groupby(["task_id", "method"]).size().max()
    print(f"tasks: {len(clean)}  seeds per task: {n_seeds}")

    print(f"\n== 1. Clean-AUC pairwise contrasts, TOST delta = {args.delta} ==")
    print(f"{'contrast':<18}{'mean':>9}{'90% CI':>22}{'TOST p':>10}{'pass':>6}")
    for a, b in itertools.combinations(METHODS, 2):
        diff = (clean[a] - clean[b]).to_numpy()
        mean, lo, hi, p = tost(diff, args.delta)
        print(f"{LABEL[a] + '-' + LABEL[b]:<18}{mean:>+9.4f}"
              f"{f'[{lo:+.4f}, {hi:+.4f}]':>22}{p:>10.4f}"
              f"{'yes' if p < 0.05 else 'no':>6}")

    print("\n== 2. Method x condition interaction: (PGD diff) - (clean diff) ==")
    print(f"{'contrast':<18}{'delta':>9}{'95% CI':>22}{'p':>10}")
    for a, b in INTERACTION_PAIRS:
        diff = ((pgd[a] - pgd[b]) - (clean[a] - clean[b])).to_numpy()
        lo, hi = boot_ci(diff, args.n_boot, args.seed)
        print(f"{LABEL[a] + '-' + LABEL[b]:<18}{diff.mean():>+9.4f}"
              f"{f'[{lo:+.4f}, {hi:+.4f}]':>22}{wilcoxon_p(diff):>10.4f}")

    print("\n== 3. 2x2 factorial decomposition (AT main, DANN main, interaction) ==")
    for metric, name in METRICS:
        m = task_means(raw, metric)
        terms = {
            "AT main": ((m["erm_at"] + m["dann_at"]) - (m["erm"] + m["dann"])) / 2,
            "DANN main": ((m["dann"] + m["dann_at"]) - (m["erm"] + m["erm_at"])) / 2,
            "AT x DANN": m["dann_at"] - m["dann"] - m["erm_at"] + m["erm"],
        }
        print(f"\n-- {name} --")
        for k, v in terms.items():
            x = v.to_numpy()
            lo, hi = boot_ci(x, args.n_boot, args.seed)
            print(f"  {k:<10}{x.mean():>+9.4f}{f'[{lo:+.4f}, {hi:+.4f}]':>22}"
                  f"  p={wilcoxon_p(x):.4g}")


if __name__ == "__main__":
    main()
