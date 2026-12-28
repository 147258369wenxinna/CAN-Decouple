"""Verify the C5 federated 3-seed run and its aggregated tables.

Usage (from D:\\research\\can_pilot, venv activated):
    python verify_c5_fed.py
    python verify_c5_fed.py --raw results_coupling_user\\raw_fed.csv --tables results_coupling_user\\tables_fed

What it checks
    1. raw_fed.csv completeness: 4 folds x 4 methods x N seeds
       (N=3 gives 48 rows, N=5 gives 80 rows), no duplicate keys, no NaN in
       finite metrics, metadata constant per fold.
    2. metric integrity: ranges, rob_gap, F1 identity, ECE after temperature
       scaling <= ECE raw.  gen_gap is NaN by design in exp_fed.py.
    3. seed stability: within-fold-method std over the N seeds.
    4. aggregation reproducibility: per_task / main are exactly what a fresh
       recomputation from raw_fed.csv gives.  fed_by_cell.csv and fed_stats.csv
       are expected to be empty: aggregate.py's cell map and paired tests are
       written for the erm/dann 2x2 and n_tasks >= 5, while federated has four
       fed* methods and four folds.  The verifier builds the federated 2x2
       cells itself for inspection.

Exit code is 1 if any hard check fails. Warnings do not fail the run.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

METHODS = ["fedavg", "fedprox", "fedavg_at", "fedprox_at"]
VEHICLES = ["impala", "traverse", "silverado", "forester"]
VEHICLES_FULL = [
    "2011-chevrolet-impala", "2011-chevrolet-traverse",
    "2016-chevrolet-silverado", "2017-subaru-forester",
]
# gen_gap is deliberately NaN for fed (no source-domain evaluation).
METRICS = [
    "auc", "f1_src", "f1_oracle", "ece", "ece_bal", "ece_raw",
    "auc_fgsm_010", "asr_fgsm_010", "auc_pgd_010", "asr_pgd_010",
    "rob_gap_010",
]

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


def verify_raw(rep, raw_path):
    print("\n--- 1. raw_fed.csv integrity ---")
    c = pd.read_csv(raw_path)
    counts = c.groupby("protocol").size().to_dict()
    print(f"[INFO] rows={len(c)}  by protocol={counts}")
    c = c[c["protocol"] == "fed"].copy()
    seeds = sorted(int(s) for s in c["seed"].unique())
    n_seeds = len(seeds)
    expected_rows = 4 * 4 * n_seeds
    rep.ok(len(c) == expected_rows,
           f"fed rows == 16 x {n_seeds} seeds = {expected_rows}",
           f"got {len(c)}")

    tasks = sorted(c["task_id"].unique())
    rep.ok(len(tasks) == 4, "fed folds == 4", f"got {len(tasks)}")
    rep.ok(sorted(c["test_vehicle"].unique()) == sorted(VEHICLES_FULL),
           "held-out vehicles are exactly the four CT&T cars",
           str(sorted(c["test_vehicle"].unique())))
    rep.ok(sorted(c["method"].unique()) == sorted(METHODS),
           "methods are exactly fedavg/fedprox/fedavg_at/fedprox_at",
           str(sorted(c["method"].unique())))
    rep.ok(seeds == list(range(n_seeds)),
           f"seeds are exactly 0..{n_seeds - 1}", str(seeds))

    expected_ids = {f"test={v}|family=all" for v in VEHICLES}
    rep.warn(set(tasks) == expected_ids,
             "task ids follow test=<vehicle>|family=all", str(tasks))

    dup = int(c.duplicated(["task_id", "method", "seed"]).sum())
    rep.ok(dup == 0, "no duplicate (fold, method, seed) keys", f"dups={dup}")

    per_task = c.groupby("task_id").size()
    rep.ok((per_task == 4 * n_seeds).all(),
           f"each fold has {4 * n_seeds} rows (4 methods x {n_seeds} seeds)",
           f"min={per_task.min()} max={per_task.max()}")
    per_method = c.groupby("method").size()
    rep.ok((per_method == 4 * n_seeds).all(),
           f"each method has {4 * n_seeds} rows",
           str(per_method.to_dict()))
    cells = c.groupby(["task_id", "method"]).size()
    rep.ok((cells == n_seeds).all(),
           f"each fold-method has exactly {n_seeds} seeds",
           f"min={cells.min()} max={cells.max()}")

    meta_ok = True
    for col in ("test_vehicle", "test_family", "n_clients", "n_test",
                "test_pos_frac", "params"):
        nun = c.groupby("task_id")[col].nunique()
        if (nun != 1).any():
            meta_ok = False
            bad = nun[nun != 1].index.tolist()[:3]
            print(f"       metadata varies in {col}: {bad}")
    rep.ok(meta_ok, "fold/model metadata constant within each fold")
    rep.ok((c["test_family"] == "all").all(),
           "fed test_family is 'all' for every row",
           str(sorted(c["test_family"].unique())))
    rep.ok((c["n_clients"] == 3).all(), "each fold has 3 training clients",
           str(sorted(c["n_clients"].unique())))
    rep.ok(c["params"].nunique() == 1, "one model size for all runs",
           f"params={int(c['params'].iloc[0])}")

    print("\n--- 2. metric integrity ---")
    missing = [m for m in METRICS if m not in c.columns]
    rep.ok(not missing, "all expected metric columns present", str(missing))
    present = [m for m in METRICS if m in c.columns]
    nan_counts = {m: int((~np.isfinite(c[m].to_numpy(float))).sum())
                  for m in present}
    rep.ok(all(v == 0 for v in nan_counts.values()),
           "no NaN/inf in finite metrics",
           str({k: v for k, v in nan_counts.items() if v}))

    rep.ok("gen_gap" in c.columns and c["gen_gap"].isna().all(),
           "gen_gap is NaN by design (fed has no source-domain eval)",
           f"non-NaN={int(c['gen_gap'].notna().sum()) if 'gen_gap' in c else 'missing'}")

    bounds = {
        "auc": (0, 1), "f1_src": (0, 1), "f1_oracle": (0, 1),
        "ece": (0, 1), "ece_bal": (0, 1), "ece_raw": (0, 1),
        "auc_fgsm_010": (0, 1), "asr_fgsm_010": (0, 1),
        "auc_pgd_010": (0, 1), "asr_pgd_010": (0, 1),
        "rob_gap_010": (-1, 1), "thr_src": (0, 1),
        "test_pos_frac": (0, 1),
    }
    bad = []
    for col, (lo, hi) in bounds.items():
        if col not in c:
            continue
        v = c[col].to_numpy(float)
        if (v < lo - 1e-9).any() or (v > hi + 1e-9).any():
            bad.append(f"{col}[{v.min():.3f},{v.max():.3f}]")
    rep.ok(not bad, "all metrics inside valid ranges", "; ".join(bad))

    d = np.abs(c["rob_gap_010"] - (c["auc"] - c["auc_pgd_010"])).max()
    rep.ok(d < 1e-6, "rob_gap_010 == auc - auc_pgd_010",
           f"max|diff|={d:.2e}")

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
    if n_bad:
        v = c[c["ece"] > c["ece_raw"] + 1e-9]
        print("       violations by vehicle:",
              v.groupby("test_vehicle").size().to_dict())
        print("       max increase:",
              f"{(v['ece'] - v['ece_raw']).max():+.4f}")

    return c


def verify_seed_stability(rep, c):
    print("\n--- 3. seed stability (std over seeds within fold-method) ---")
    cols = ["auc", "f1_src", "ece", "auc_pgd_010"]
    stab = c.groupby(["task_id", "method"])[cols].std(ddof=1)
    for col, thr in (("auc", 0.01), ("f1_src", 0.05),
                     ("ece", 0.02), ("auc_pgd_010", 0.03)):
        s = stab[col].to_numpy(float)
        n_bad = int((s > thr).sum())
        rep.warn(n_bad == 0, f"{col} seed std <= {thr}",
                 f"median={np.median(s):.5f} max={s.max():.5f} "
                 f"cells>{thr}: {n_bad}")
    for col in ("auc", "f1_src", "ece", "auc_pgd_010"):
        worst = stab.sort_values(col, ascending=False).head(3)
        for (task, method), row in worst.iterrows():
            print(f"       worst {col} std: {task} / {method} = {row[col]:.5f}")

    print("\n[INFO] AUC by seed (mean over 4 folds):")
    sm = c.groupby(["method", "seed"])["auc"].mean().unstack("seed")
    print("       method       " + "  ".join(f"s{s}" for s in sm.columns))
    for m in METHODS:
        print(f"       {m:10s}  " + "  ".join(f"{sm.loc[m, s]:.5f}"
                                              for s in sm.columns))


def verify_tables(rep, c, tables_dir):
    print("\n--- 4. aggregation reproducibility ---")
    n_seeds = int(c["seed"].nunique())
    prefix = os.path.join(tables_dir, "fed")
    needed = [f"{prefix}_{x}.csv" for x in
              ("main", "by_cell", "per_task", "stats")]
    missing = [p for p in needed if not os.path.exists(p)]
    rep.ok(not missing, "all four fed table CSVs exist", str(missing))
    if missing:
        return

    pt = pd.read_csv(f"{prefix}_per_task.csv")
    expected_pt = c.groupby(["protocol", "task_id", "method"],
                            as_index=False)[METRICS].mean()

    rep.ok(len(pt) == 16, "per_task rows == 16", f"got {len(pt)}")
    rep.ok(sorted(pt["method"].unique()) == sorted(METHODS),
           "per_task has 4 methods")
    rep.ok((pt.groupby("method").size() == 4).all(),
           "per_task has 4 folds per method",
           str(pt.groupby("method").size().to_dict()))
    rep.ok(pt[METRICS].notna().all().all(), "per_task has no NaN in metrics")

    key_pt = set(zip(pt["task_id"], pt["method"]))
    key_ex = set(zip(expected_pt["task_id"], expected_pt["method"]))
    rep.ok(key_pt == key_ex, "per_task fold/method keys match raw")

    merged = pt.merge(expected_pt, on=["protocol", "task_id", "method"],
                      suffixes=("_got", "_exp"))
    max_d = 0.0
    for m in METRICS:
        d = np.abs(merged[f"{m}_got"] - merged[f"{m}_exp"]).max()
        max_d = max(max_d, float(d))
    rep.ok(max_d < 1e-9, "per_task values reproduce from raw",
           f"max|diff|={max_d:.2e}")

    main = pd.read_csv(f"{prefix}_main.csv")
    rep.ok(len(main) == 4, "main rows == 4", f"got {len(main)}")
    rep.ok(set(main["method"]) == set(METHODS), "main methods correct")
    rep.ok((main["n_tasks"] == 4).all(), "main n_tasks == 4",
           str(main["n_tasks"].tolist()))

    max_mean = 0.0
    max_std = 0.0
    for _, row in main.iterrows():
        sub = pt[pt["method"] == row["method"]]
        for m in METRICS:
            max_mean = max(max_mean, abs(row[f"{m}_mean"] - sub[m].mean()))
            max_std = max(max_std, abs(row[f"{m}_std"] - sub[m].std(ddof=1)))
    rep.ok(max_mean < 1e-9, "main means reproduce from per_task",
           f"max|diff|={max_mean:.2e}")
    rep.ok(max_std < 1e-9, "main std (ddof=1) reproduces from per_task",
           f"max|diff|={max_std:.2e}")

    max_raw = 0.0
    for _, row in main.iterrows():
        sub = c[c["method"] == row["method"]]
        for m in METRICS:
            max_raw = max(max_raw, abs(row[f"{m}_mean"] - sub[m].mean()))
    rep.ok(max_raw < 1e-9,
           f"main means equal direct {4 * n_seeds}-row raw means",
           f"max|diff|={max_raw:.2e}")

    # aggregate.py's cell map and paired tests target the erm/dann 2x2 and
    # n_tasks >= 5.  Federated has four fed* methods and four folds, so these
    # two files are expected to be empty.
    for name, why in (
        ("by_cell", "aggregate cell map knows erm/dann only"),
        ("stats", "4 folds < 5, paired tests skipped"),
    ):
        path = f"{prefix}_{name}.csv"
        size = os.path.getsize(path)
        empty = size <= 1
        if not empty:
            try:
                empty = len(pd.read_csv(path)) == 0
            except pd.errors.EmptyDataError:
                empty = True
        rep.ok(empty, f"fed_{name}.csv is empty ({why})", f"bytes={size}")
    print("       note: the federated 2x2 cells are built below by mapping")
    print("       fedavg/fedprox -> ERM/DANN and *_at -> AT yes/no.")

    print(f"\n[INFO] {n_seeds}-seed federated main table "
          "(mean +/- std over 4 folds):")
    cols = ["auc", "f1_src", "ece", "ece_bal", "auc_pgd_010", "asr_pgd_010"]
    print("       method       n   " + "  ".join(f"{m:>15s}" for m in cols))
    for _, row in main.iterrows():
        vals = "  ".join(f"{row[f'{m}_mean']:.4f}+/-{row[f'{m}_std']:.4f}"
                         for m in cols)
        print(f"       {row['method']:10s} {int(row['n_tasks']):3d}   {vals}")

    print(f"\n[INFO] federated 2x2 cells "
          f"(mean over 4 folds and {n_seeds} seeds):")
    cell_map = [
        ("ERM", "no", "fedavg"),
        ("DANN", "no", "fedprox"),
        ("ERM", "yes", "fedavg_at"),
        ("DANN", "yes", "fedprox_at"),
    ]
    print("       DG    AT   method       AUC      PGD AUC   ASR PGD   ECE")
    for dg, at, method in cell_map:
        sub = pt[pt["method"] == method]
        print(f"       {dg:5s} {at:3s}  {method:10s}  "
              f"{sub['auc'].mean():.4f}   {sub['auc_pgd_010'].mean():.4f}    "
              f"{sub['asr_pgd_010'].mean():.4f}    {sub['ece'].mean():.4f}")

    print("\n[INFO] per-fold seed-averaged AUC / F1@src / ECE / PGD AUC:")
    for _, row in pt.sort_values(["task_id", "method"]).iterrows():
        print(f"       {row['task_id']:30s} {row['method']:10s} "
              f"AUC={row['auc']:.4f} F1={row['f1_src']:.4f} "
              f"ECE={row['ece']:.4f} PGD={row['auc_pgd_010']:.4f}")

    return pt, main


def verify_plausibility(rep, main):
    print("\n--- 5. plausibility bands (main-table means) ---")
    bands = {
        "auc": (0.98, 1.0), "f1_src": (0.85, 1.0),
        "ece": (0.03, 0.25), "ece_bal": (0.15, 0.60),
        "auc_pgd_010": (0.70, 0.999), "asr_pgd_010": (0.0, 0.20),
    }
    for m, (lo, hi) in bands.items():
        v = main[f"{m}_mean"].to_numpy(float)
        inside = bool(((v >= lo) & (v <= hi)).all())
        rep.warn(inside, f"{m}_mean in [{lo}, {hi}]",
                 f"range=[{v.min():.4f},{v.max():.4f}]")


def print_seed0(rep, c, main):
    n_seeds = int(c["seed"].nunique())
    s0 = c[c["seed"] == 0].groupby("method")[METRICS].mean()
    print(f"\n[INFO] seed-0 vs {n_seeds}-seed mean (key metrics):")
    print(f"       method       metric         seed0   {n_seeds}seed    delta")
    for method in METHODS:
        for metric in ("auc", "f1_src", "ece", "auc_pgd_010"):
            v0 = float(s0.loc[method, metric])
            vn = float(main.loc[main["method"] == method,
                                f"{metric}_mean"].iloc[0])
            print(f"       {method:10s}  {metric:12s}  {v0:.5f}  {vn:.5f}  "
                  f"{vn - v0:+.5f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default=os.path.join(
        HERE, "results_coupling_user", "raw_fed.csv"))
    ap.add_argument("--tables", default=os.path.join(
        HERE, "results_coupling_user", "tables_fed"))
    ap.add_argument("--report", default="verify_c5_fed_report.txt",
                    help="also write the full output to this file")
    args = ap.parse_args(argv)

    tee = Tee(args.report)
    sys.stdout = tee
    try:
        print("=" * 72)
        print("C5 federated verification (4 folds x 4 methods x N seeds; N auto)")
        print(f"raw    : {args.raw}")
        print(f"tables : {args.tables}")
        print("=" * 72)

        rep = Report()
        c = verify_raw(rep, args.raw)
        verify_seed_stability(rep, c)
        out = verify_tables(rep, c, args.tables)
        if out:
            _, main_df = out
            verify_plausibility(rep, main_df)
            print_seed0(rep, c, main_df)
        code = rep.summary()
        print(f"[INFO] full report saved to {tee.path}")
        return code
    finally:
        tee.close()


if __name__ == "__main__":
    sys.exit(main())
