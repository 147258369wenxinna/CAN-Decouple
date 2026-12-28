"""Verify the C4 coupled 5-seed run and its aggregated tables.

Usage (from D:\\research\\can_pilot, venv activated):
    python verify_c4.py
    python verify_c4.py --raw results_coupling_user\\raw.csv --tables results_coupling_user\\tables

What it checks
    1. raw.csv completeness: 28 tasks x 4 methods x 5 seeds = 560 coupled rows,
       no duplicate keys, no NaN, metadata constant within a task.
    2. metric integrity: ranges, derived columns (gen_gap, rob_gap), F1 identity,
       ECE after temperature scaling <= ECE raw.
    3. seed stability: within-task-method std over the 5 seeds.
    4. aggregation reproducibility: per_task / main / by_cell / stats are exactly
       what a fresh recomputation from raw.csv gives.
    5. statistics reproducibility: Wilcoxon, bootstrap CI, Cliff's delta, Holm.
    6. regression: seed 0 means must match the C3 single-seed coupled table.

Exit code is 1 if any hard check fails. Warnings do not fail the run.
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps

METHODS = ["erm", "dann", "erm_at", "dann_at"]
CONTRASTS = [
    ("dann", "erm"), ("erm_at", "erm"), ("dann_at", "dann"),
    ("dann_at", "erm"), ("dann_at", "erm_at"), ("erm_at", "dann"),
]
METRICS = [
    "auc", "f1_src", "f1_oracle", "ece", "ece_raw", "gen_gap",
    "auc_fgsm_010", "asr_fgsm_010", "auc_pgd_010", "asr_pgd_010",
    "rob_gap_010",
]

# C3 single-seed coupled table (docs/w2/C3_协议试点.md), rounded to 3 decimals.
REF_SEED0 = {
    "erm":     {"auc": 0.994, "f1_src": 0.894, "f1_oracle": 0.982,
                "ece": 0.360, "ece_raw": 0.461, "gen_gap": -0.003,
                "auc_pgd_010": 0.911, "asr_pgd_010": 0.021},
    "dann":    {"auc": 0.994, "f1_src": 0.894, "f1_oracle": 0.978,
                "ece": 0.362, "ece_raw": 0.472, "gen_gap": -0.006,
                "auc_pgd_010": 0.926, "asr_pgd_010": 0.026},
    "erm_at":  {"auc": 0.993, "f1_src": 0.897, "f1_oracle": 0.942,
                "ece": 0.364, "ece_raw": 0.492, "gen_gap": -0.005,
                "auc_pgd_010": 0.933, "asr_pgd_010": 0.025},
    "dann_at": {"auc": 0.993, "f1_src": 0.883, "f1_oracle": 0.964,
                "ece": 0.378, "ece_raw": 0.497, "gen_gap": -0.008,
                "auc_pgd_010": 0.935, "asr_pgd_010": 0.013},
}

HERE = os.path.dirname(os.path.abspath(__file__))


class Tee:
    """Mirror stdout into a UTF-8 report file."""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.file = open(self.path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        sys.stdout = self.stdout
        self.file.close()


class Report:
    def __init__(self):
        self.n_pass = 0
        self.fails = []
        self.warns = []

    def ok(self, cond, name, detail=""):
        cond = bool(cond)
        tag = "[PASS]" if cond else "[FAIL]"
        if cond:
            self.n_pass += 1
        else:
            self.fails.append(name)
        print(f"{tag} {name}" + (f" | {detail}" if detail else ""))
        return cond

    def warn(self, cond, name, detail=""):
        cond = bool(cond)
        tag = "[PASS]" if cond else "[WARN]"
        if cond:
            self.n_pass += 1
        else:
            self.warns.append(name)
        print(f"{tag} {name}" + (f" | {detail}" if detail else ""))
        return cond

    def summary(self):
        print()
        print("=" * 72)
        print(f"SUMMARY: {self.n_pass} passed, {len(self.fails)} failed, "
              f"{len(self.warns)} warnings")
        if self.fails:
            print("FAILED CHECKS:")
            for x in self.fails:
                print("  - " + x)
        if self.warns:
            print("WARNINGS:")
            for x in self.warns:
                print("  - " + x)
        print("=" * 72)
        return 0 if not self.fails else 1


def _close(a, b, atol=1e-9):
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float),
                            rtol=0.0, atol=atol))


def _bootstrap_ci(x, n=10000, alpha=0.05, seed=0):
    x = np.asarray(x, dtype=float).ravel()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return tuple(np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0]))


def _cliffs_delta(a, b):
    gt = sum(int(np.sum(x > b)) for x in a)
    lt = sum(int(np.sum(x < b)) for x in a)
    return (gt - lt) / (len(a) * len(b))


def _holm(pvals):
    p = np.asarray(pvals, dtype=float).ravel()
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def _wilcoxon(a, b):
    if np.allclose(a - b, 0.0):
        return 0.0, 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sps.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def verify_raw(rep, raw_path):
    print("\n--- 1. raw.csv integrity ---")
    raw = pd.read_csv(raw_path)
    counts = raw.groupby("protocol").size().to_dict()
    print(f"[INFO] raw rows={len(raw)}  by protocol={counts}")

    c = raw[raw["protocol"] == "coupled"].copy()
    rep.ok(len(c) == 560, "coupled rows == 560", f"got {len(c)}")

    tasks = sorted(c["task_id"].unique())
    rep.ok(len(tasks) == 28, "coupled tasks == 28", f"got {len(tasks)}")
    rep.ok(sorted(c["method"].unique()) == sorted(METHODS),
           "methods are exactly erm/dann/erm_at/dann_at",
           str(sorted(c["method"].unique())))
    seeds = sorted(int(s) for s in c["seed"].unique())
    rep.ok(seeds == [0, 1, 2, 3, 4], "seeds are exactly 0..4", str(seeds))

    dup = int(c.duplicated(["task_id", "method", "seed"]).sum())
    rep.ok(dup == 0, "no duplicate (task, method, seed) keys", f"dups={dup}")

    per_task = c.groupby("task_id").size()
    rep.ok((per_task == 20).all(), "each task has 20 rows (4 methods x 5 seeds)",
           f"min={per_task.min()} max={per_task.max()}")
    per_method = c.groupby("method").size()
    rep.ok((per_method == 140).all(), "each method has 140 rows",
           str(per_method.to_dict()))

    # Metadata must be constant within a task (same split, same model size).
    meta_ok = True
    for col in ("test_vehicle", "test_family", "n_train", "n_val", "n_test",
                "test_pos_frac", "params"):
        nun = c.groupby("task_id")[col].nunique()
        if (nun != 1).any():
            meta_ok = False
            bad = nun[nun != 1].index.tolist()[:3]
            print(f"       metadata varies in {col}: {bad}")
    rep.ok(meta_ok, "split/model metadata constant within each task")
    rep.ok(c["params"].nunique() == 1, "one model size for all runs",
           f"params={int(c['params'].iloc[0])}")

    print("\n--- 2. metric integrity ---")
    missing = [m for m in METRICS if m not in c.columns]
    rep.ok(not missing, "all expected metric columns present", str(missing))
    present = [m for m in METRICS if m in c.columns]

    nan_counts = {m: int((~np.isfinite(c[m].to_numpy(float))).sum())
                  for m in present}
    rep.ok(all(v == 0 for v in nan_counts.values()),
           "no NaN/inf in metrics", str({k: v for k, v in nan_counts.items() if v}))

    bounds = {
        "auc": (0, 1), "f1_src": (0, 1), "f1_oracle": (0, 1),
        "ece": (0, 1), "ece_raw": (0, 1), "auc_fgsm_010": (0, 1),
        "asr_fgsm_010": (0, 1), "auc_pgd_010": (0, 1), "asr_pgd_010": (0, 1),
        "gen_gap": (-1, 1), "rob_gap_010": (-1, 1),
        "thr_src": (0, 1), "test_pos_frac": (0, 1),
    }
    bad = []
    for col, (lo, hi) in bounds.items():
        if col not in c:
            continue
        v = c[col].to_numpy(float)
        if (v < lo - 1e-9).any() or (v > hi + 1e-9).any():
            bad.append(f"{col}[{v.min():.3f},{v.max():.3f}]")
    rep.ok(not bad, "all metrics inside valid ranges", "; ".join(bad))
    rep.ok((c["temperature"] > 0).all(), "temperature > 0")
    rep.ok((c["logit_std"] > 0).all(), "logit_std > 0")

    # Derived columns.
    if "gen_gap" in c:
        d = np.abs(c["gen_gap"] - (c["auc_src"] - c["auc"])).max()
        rep.ok(d < 1e-6, "gen_gap == auc_src - auc", f"max|diff|={d:.2e}")
    if "rob_gap_010" in c:
        d = np.abs(c["rob_gap_010"] - (c["auc"] - c["auc_pgd_010"])).max()
        rep.ok(d < 1e-6, "rob_gap_010 == auc - auc_pgd_010",
               f"max|diff|={d:.2e}")

    # F1 must be the harmonic mean of the reported precision/recall.
    p = c["precision_src"].to_numpy(float)
    r = c["recall_src"].to_numpy(float)
    f = c["f1_src"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f_hat = np.where((p + r) > 0, 2 * p * r / (p + r), 0.0)
    d = np.nanmax(np.abs(f - f_hat))
    rep.ok(d < 1e-6, "F1@src == harmonic mean(precision, recall)",
           f"max|diff|={d:.2e}")

    n_bad = int((c["ece"] > c["ece_raw"] + 1e-9).sum())
    rep.warn(n_bad == 0, "ECE after temperature scaling <= ECE raw",
             f"violations={n_bad}")

    return c


def verify_seed_stability(rep, c):
    print("\n--- 3. seed stability (std over 5 seeds within task-method) ---")
    cols = ["auc", "f1_src", "ece", "auc_pgd_010"]
    stab = c.groupby(["task_id", "method"])[cols].std(ddof=1)
    for col, thr in (("auc", 0.01), ("f1_src", 0.05),
                     ("ece", 0.02), ("auc_pgd_010", 0.03)):
        s = stab[col].to_numpy(float)
        n_bad = int((s > thr).sum())
        rep.warn(n_bad == 0, f"{col} seed std <= {thr}",
                 f"median={np.median(s):.5f} max={s.max():.5f} "
                 f"cells>{thr}: {n_bad}")
    worst = stab.sort_values("auc", ascending=False).head(3)
    for (task, method), row in worst.iterrows():
        print(f"       worst AUC std: {task} / {method} = {row['auc']:.5f}")

    print("\n[INFO] AUC by seed (mean over 28 tasks):")
    sm = c.groupby(["method", "seed"])["auc"].mean().unstack("seed")
    print("       method     " + "  ".join(f"s{s}" for s in sm.columns))
    for m in METHODS:
        print(f"       {m:9s}  " + "  ".join(f"{sm.loc[m, s]:.5f}"
                                              for s in sm.columns))


def verify_tables(rep, c, tables_dir):
    print("\n--- 4. aggregation reproducibility ---")
    prefix = os.path.join(tables_dir, "coupled")
    needed = [f"{prefix}_{x}.csv" for x in
              ("main", "by_cell", "per_task", "stats")]
    missing = [p for p in needed if not os.path.exists(p)]
    rep.ok(not missing, "all four coupled table CSVs exist", str(missing))
    if missing:
        return

    pt = pd.read_csv(f"{prefix}_per_task.csv")
    expected_pt = c.groupby(["protocol", "task_id", "method"],
                            as_index=False)[METRICS].mean()

    rep.ok(len(pt) == 112, "per_task rows == 112", f"got {len(pt)}")
    rep.ok(sorted(pt["method"].unique()) == sorted(METHODS),
           "per_task has 4 methods")
    rep.ok((pt.groupby("method").size() == 28).all(),
           "per_task has 28 tasks per method",
           str(pt.groupby("method").size().to_dict()))
    rep.ok(pt[METRICS].notna().all().all(), "per_task has no NaN")

    key_pt = set(zip(pt["task_id"], pt["method"]))
    key_ex = set(zip(expected_pt["task_id"], expected_pt["method"]))
    rep.ok(key_pt == key_ex, "per_task task/method keys match raw")

    max_d = 0.0
    for m in METRICS:
        merged = pt.merge(expected_pt, on=["protocol", "task_id", "method"],
                          suffixes=("_got", "_exp"))
        d = np.abs(merged[f"{m}_got"] - merged[f"{m}_exp"]).max()
        max_d = max(max_d, float(d))
    rep.ok(max_d < 1e-9, "per_task values reproduce from raw",
           f"max|diff|={max_d:.2e}")

    # main.csv
    main = pd.read_csv(f"{prefix}_main.csv")
    rep.ok(len(main) == 4, "main rows == 4", f"got {len(main)}")
    rep.ok(set(main["method"]) == set(METHODS), "main methods correct")
    rep.ok((main["n_tasks"] == 28).all(), "main n_tasks == 28",
           str(main["n_tasks"].tolist()))

    max_mean = 0.0
    max_std = 0.0
    for _, row in main.iterrows():
        sub = pt[pt["method"] == row["method"]]
        for m in METRICS:
            got_mu = row[f"{m}_mean"]
            got_sd = row[f"{m}_std"]
            exp_mu = sub[m].mean()
            exp_sd = sub[m].std(ddof=1)
            max_mean = max(max_mean, abs(got_mu - exp_mu))
            max_std = max(max_std, abs(got_sd - exp_sd))
    rep.ok(max_mean < 1e-9, "main means reproduce from per_task",
           f"max|diff|={max_mean:.2e}")
    rep.ok(max_std < 1e-9, "main std (ddof=1) reproduces from per_task",
           f"max|diff|={max_std:.2e}")

    # Direct raw mean must equal main mean because seeds are balanced.
    max_raw = 0.0
    for _, row in main.iterrows():
        sub = c[c["method"] == row["method"]]
        for m in METRICS:
            max_raw = max(max_raw, abs(row[f"{m}_mean"] - sub[m].mean()))
    rep.ok(max_raw < 1e-9, "main means equal direct 140-row raw means",
           f"max|diff|={max_raw:.2e}")

    # by_cell.csv
    cells = pd.read_csv(f"{prefix}_by_cell.csv")
    rep.ok(len(cells) == 4, "by_cell rows == 4", f"got {len(cells)}")
    rep.ok((cells["n"] == 28).all(), "by_cell n == 28")
    max_cell = 0.0
    for _, row in cells.iterrows():
        sub = pt[pt["method"] == row["method"]]
        for m in ("auc", "auc_pgd_010", "asr_pgd_010", "ece", "gen_gap"):
            max_cell = max(max_cell, abs(row[m] - sub[m].mean()))
    rep.ok(max_cell < 1e-9, "by_cell means reproduce from per_task",
           f"max|diff|={max_cell:.2e}")

    print("\n[INFO] 5-seed main table (mean +/- std over 28 tasks):")
    cols = ["auc", "f1_src", "ece", "auc_pgd_010", "asr_pgd_010"]
    print("       method     n   " + "  ".join(f"{m:>15s}" for m in cols))
    for _, row in main.iterrows():
        vals = "  ".join(f"{row[f'{m}_mean']:.4f}+/-{row[f'{m}_std']:.4f}"
                         for m in cols)
        print(f"       {row['method']:9s} {int(row['n_tasks']):3d}   {vals}")

    return pt, main, cells


def verify_stats(rep, c, tables_dir):
    print("\n--- 5. statistics reproducibility (clean AUC) ---")
    # Recompute the task-level means from raw.csv (not from the CSV round-trip):
    # exact ties between two methods can flip a Wilcoxon rank on a 1-ulp
    # difference, which would create a spurious mismatch.
    pt = c.groupby(["protocol", "task_id", "method"], as_index=False)[METRICS].mean()
    stats_path = os.path.join(tables_dir, "coupled_stats.csv")
    st = pd.read_csv(stats_path)
    expected_names = [f"{a} vs {b}" for a, b in CONTRASTS]

    rep.ok(len(st) == 6, "stats rows == 6", f"got {len(st)}")
    rep.ok(list(st["contrast"]) == expected_names,
           "contrast names and order correct", str(list(st["contrast"])))
    rep.ok((st["n_tasks"] == 28).all(), "stats n_tasks == 28",
           str(st["n_tasks"].tolist()))
    num_cols = ["mean_diff", "ci_lo", "ci_hi", "wilcoxon_stat",
                "p_raw", "cliffs_delta", "p_holm"]
    rep.ok(st[num_cols].notna().all().all(), "stats table has no NaN")

    rep.ok(((st["p_raw"] >= 0) & (st["p_raw"] <= 1)).all(),
           "p_raw in [0,1]")
    rep.ok(((st["p_holm"] >= 0) & (st["p_holm"] <= 1)).all(),
           "p_holm in [0,1]")
    rep.ok((st["p_holm"] >= st["p_raw"] - 1e-12).all(),
           "Holm-adjusted p >= raw p")
    rep.ok((st["ci_lo"] <= st["mean_diff"] + 1e-12).all() and
           (st["mean_diff"] <= st["ci_hi"] + 1e-12).all(),
           "mean_diff inside its 95% CI")
    rep.ok(((st["cliffs_delta"] >= -1) & (st["cliffs_delta"] <= 1)).all(),
           "Cliff's delta in [-1,1]")

    wide = pt.pivot_table(index=["protocol", "task_id"], columns="method",
                          values="auc")
    max_diff = 0.0
    max_p = 0.0
    max_ci = 0.0
    max_delta = 0.0
    for i, (a, b) in enumerate(CONTRASTS):
        row = st.iloc[i]
        va = wide[a].to_numpy(float)
        vb = wide[b].to_numpy(float)
        diff = va - vb
        stat, p = _wilcoxon(va, vb)
        lo, hi = _bootstrap_ci(diff)
        cd = _cliffs_delta(va, vb)
        max_diff = max(max_diff, abs(row["mean_diff"] - diff.mean()))
        max_p = max(max_p, abs(row["p_raw"] - p),
                    abs(row["wilcoxon_stat"] - stat))
        max_ci = max(max_ci, abs(row["ci_lo"] - lo), abs(row["ci_hi"] - hi))
        max_delta = max(max_delta, abs(row["cliffs_delta"] - cd))

    rep.ok(max_diff < 1e-9, "mean_diff reproduces", f"max|diff|={max_diff:.2e}")
    rep.ok(max_p < 1e-9, "Wilcoxon stat/p reproduce",
           f"max|diff|={max_p:.2e}")
    rep.ok(max_ci < 1e-9, "bootstrap CI reproduces",
           f"max|diff|={max_ci:.2e}")
    rep.ok(max_delta < 1e-9, "Cliff's delta reproduces",
           f"max|diff|={max_delta:.2e}")

    holm = _holm(st["p_raw"].to_numpy(float))
    rep.ok(np.max(np.abs(holm - st["p_holm"].to_numpy(float))) < 1e-9,
           "Holm adjustment reproduces",
           f"max|diff|={np.max(np.abs(holm - st['p_holm'])):.2e}")
    sig = st["p_holm"].to_numpy(float) < 0.05
    rep.ok((st["significant_0.05"].to_numpy(bool) == sig).all(),
           "significant_0.05 flag consistent with p_holm")

    print("\n[INFO] paired tests on clean AUC:")
    for _, row in st.iterrows():
        print(f"       {row['contrast']:20s} "
              f"diff={row['mean_diff']:+.4f} "
              f"CI=[{row['ci_lo']:+.4f},{row['ci_hi']:+.4f}] "
              f"p_raw={row['p_raw']:.4g} p_holm={row['p_holm']:.4g} "
              f"delta={row['cliffs_delta']:+.3f}")
    print("       note: aggregate.py currently tests clean AUC only; "
          "PGD/F1/ECE tests are the C7 extension.")


def verify_reference(rep, c):
    print("\n--- 6. regression against C3 seed-0 coupled table ---")
    s0 = c[c["seed"] == 0].groupby("method")[list(REF_SEED0["erm"].keys())].mean()
    worst = 0.0
    worst_item = ""
    for method, refs in REF_SEED0.items():
        for metric, ref in refs.items():
            got = float(s0.loc[method, metric])
            d = abs(got - ref)
            if d > worst:
                worst, worst_item = d, f"{method}/{metric} ref={ref:.3f} got={got:.4f}"
    rep.ok(worst <= 0.005, "seed-0 means match C3 table (tol 0.005)",
           f"worst={worst:.4f} ({worst_item})")
    rep.warn(worst <= 0.0015, "seed-0 means match C3 table (tol 0.0015)",
             f"worst={worst:.4f} ({worst_item})")

    print("\n[INFO] seed-0 vs 5-seed mean (key metrics):")
    print("       method     metric         seed0    5seed    delta")
    for method in METHODS:
        for metric in ("auc", "f1_src", "ece", "auc_pgd_010"):
            v0 = float(s0.loc[method, metric])
            v5 = float(c[c["method"] == method][metric].mean())
            print(f"       {method:9s}  {metric:12s}  {v0:.5f}  {v5:.5f}  "
                  f"{v5 - v0:+.5f}")


def verify_plausibility(rep, main):
    print("\n--- 7. plausibility bands (5-seed means) ---")
    bands = {
        "auc": (0.98, 1.0), "f1_src": (0.80, 0.95),
        "ece": (0.30, 0.45), "auc_pgd_010": (0.85, 0.98),
        "asr_pgd_010": (0.0, 0.10),
    }
    for m, (lo, hi) in bands.items():
        v = main[f"{m}_mean"].to_numpy(float)
        inside = bool(((v >= lo) & (v <= hi)).all())
        rep.warn(inside, f"{m}_mean in [{lo}, {hi}]",
                 f"range=[{v.min():.4f},{v.max():.4f}]")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default=os.path.join(
        HERE, "results_coupling_user", "raw.csv"))
    ap.add_argument("--tables", default=os.path.join(
        HERE, "results_coupling_user", "tables"))
    ap.add_argument("--skip-reference", action="store_true",
                    help="skip the C3 seed-0 regression (synthetic tests only)")
    ap.add_argument("--report", default="verify_c4_report.txt",
                    help="also write the full output to this file")
    args = ap.parse_args(argv)

    tee = Tee(args.report)
    sys.stdout = tee
    try:
        print("=" * 72)
        print("C4 verification")
        print(f"raw    : {args.raw}")
        print(f"tables : {args.tables}")
        print("=" * 72)

        rep = Report()
        c = verify_raw(rep, args.raw)
        verify_seed_stability(rep, c)
        out = verify_tables(rep, c, args.tables)
        if out:
            _, main_df, _ = out
            verify_stats(rep, c, args.tables)
            if not args.skip_reference:
                verify_reference(rep, c)
            verify_plausibility(rep, main_df)
        code = rep.summary()
        print(f"[INFO] full report saved to {tee.path}")
        return code
    finally:
        tee.close()


if __name__ == "__main__":
    sys.exit(main())
