"""C7: extend paired statistics beyond clean AUC, plus descriptive federated CIs.

The existing aggregate.py runs the six pre-registered contrasts on clean AUC
only.  C7 needs the same contrasts on the other paper-facing metrics so that
RQ2 (AT cost), RQ4 (calibration) and the robustness claims are not backed by
point estimates alone.

What this script does
    * coupling protocols (coupled / lovo by default):
        seed-average each (task, method), then per metric run
        paired Wilcoxon + bootstrap CI + Cliff's delta for the six contrasts.
        Holm correction is applied *within each (protocol, metric)* family,
        i.e. six tests per family, which matches "one metric, six
        pre-registered contrasts".
    * federated protocol:
        descriptive only.  Unit = fold (4 folds), seeds averaged inside a
        fold; CI from a fold-cluster bootstrap.  No p-values: 4 folds cannot
        support a meaningful Wilcoxon test and the paper does not claim one.

Outputs (under --out)
    stats_ext.csv / stats_ext.md      coupling paired tests, all metrics
    fed_desc.csv / fed_desc.md        federated descriptive CIs
    fed_by_fold.csv                   per-fold seed means

Usage
    python stats_ext.py --raw results_coupling_user/raw.csv \
        --raw-fed results_coupling_user/raw_fed.csv --out tables_c7
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from metrics import bootstrap_ci, cliffs_delta, holm, paired_wilcoxon

# Paper-facing metrics.  ECE / ASR are lower-is-better.
METRICS = [
    ("auc", "clean AUC", True),
    ("f1_src", "F1@src", True),
    ("ece", "ECE", False),
    ("auc_pgd_010", "PGD AUC (eps=0.10)", True),
    ("asr_pgd_010", "ASR PGD (eps=0.10)", False),
]
METRIC_NAMES = {k: v for k, v, _ in METRICS}
HIGHER_BETTER = {k: h for k, _, h in METRICS}

METHOD_ORDER = ["erm", "dann", "erm_at", "dann_at"]
FED_METHOD_ORDER = ["fedavg", "fedprox", "fedavg_at", "fedprox_at"]
# Six unique 2x2 contrasts (the old list repeated dann_at vs dann and had
# only five unique pairs while Holm used m=6; fixed 2026-12-06 for C7).
CONTRASTS = [
    ("dann", "erm"), ("erm_at", "erm"), ("dann_at", "dann"),
    ("dann_at", "erm"), ("dann_at", "erm_at"), ("erm_at", "dann"),
]


def _seed_mean(df: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    have = [m for m in metrics if m in df.columns]
    sub = df[keys + have].copy()
    return sub.groupby(keys, as_index=False)[have].mean()


def _direction(mean_diff: float, higher_better: bool) -> str:
    if not np.isfinite(mean_diff) or mean_diff == 0:
        return "none"
    good = (mean_diff > 0) if higher_better else (mean_diff < 0)
    return "better" if good else "worse"


def coupling_stats(raw: str, protocols: list[str], out: str,
                   min_tasks: int = 4) -> pd.DataFrame:
    df = pd.read_csv(raw)
    df = df[df["protocol"].isin(protocols)].copy()
    if df.empty:
        raise SystemExit(f"no rows for protocols {protocols} in {raw}")

    metric_keys = [k for k, _, _ in METRICS]
    keys = ["protocol", "task_id", "method"]
    pt = _seed_mean(df, keys, metric_keys)

    rows = []
    for protocol in protocols:
        sub = pt[pt["protocol"] == protocol]
        if sub.empty:
            continue
        for metric in metric_keys:
            if metric not in sub.columns:
                continue
            wide = sub.pivot_table(
                index="task_id", columns="method", values=metric
            )
            fam_rows, fam_p = [], []
            for a, b in CONTRASTS:
                if a not in wide.columns or b not in wide.columns:
                    continue
                pair = wide[[a, b]].dropna()
                if len(pair) < min_tasks:
                    continue
                va = pair[a].to_numpy(dtype=float)
                vb = pair[b].to_numpy(dtype=float)
                diff = va - vb
                stat, p = paired_wilcoxon(va, vb)
                lo, hi = bootstrap_ci(diff, n=10000, seed=0)
                fam_rows.append({
                    "protocol": protocol,
                    "metric": metric,
                    "metric_name": METRIC_NAMES[metric],
                    "higher_better": HIGHER_BETTER[metric],
                    "contrast": f"{a} vs {b}",
                    "n_tasks": len(pair),
                    "mean_a": float(va.mean()),
                    "mean_b": float(vb.mean()),
                    "mean_diff": float(diff.mean()),
                    "median_diff": float(np.median(diff)),
                    "ci_lo": float(lo),
                    "ci_hi": float(hi),
                    "wilcoxon_stat": float(stat),
                    "p_raw": float(p),
                    "cliffs_delta": float(cliffs_delta(va, vb)),
                    "direction": _direction(float(diff.mean()), HIGHER_BETTER[metric]),
                    # Exact two-sided Wilcoxon cannot reach 0.05 below n=6.
                    "low_power": bool(len(pair) < 6),
                })
                fam_p.append(p)
            if not fam_rows:
                continue
            adj = holm(np.asarray(fam_p))
            for r, pa in zip(fam_rows, adj):
                r["p_holm"] = float(pa)
                r["significant_0.05"] = bool(pa < 0.05)
            rows.extend(fam_rows)

    stats = pd.DataFrame(rows)
    os.makedirs(out, exist_ok=True)
    stats.to_csv(os.path.join(out, "stats_ext.csv"), index=False)
    with open(os.path.join(out, "stats_ext.md"), "w", encoding="utf-8") as f:
        f.write(_stats_md(stats, protocols))
    return stats


def _stats_md(stats: pd.DataFrame, protocols: list[str]) -> str:
    lines = [
        "# C7 paired statistics (extended)",
        "",
        "Unit: task (seed-averaged). Test: two-sided paired Wilcoxon;",
        "CI: 10k percentile bootstrap of the mean difference;",
        "effect: Cliff's delta. Holm correction applied within each",
        "(protocol, metric) family of six pre-registered contrasts.",
        "",
    ]
    for protocol in protocols:
        sub = stats[stats["protocol"] == protocol]
        if sub.empty:
            continue
        lines += [f"## {protocol}", ""]
        for metric in [k for k, _, _ in METRICS]:
            msub = sub[sub["metric"] == metric]
            if msub.empty:
                continue
            lines += [
                f"### {METRIC_NAMES[metric]}",
                "",
                "| contrast | n | mean A | mean B | mean Δ | 95% CI | Cliff's δ | p (Holm) | sig |",
                "|---|---:|---:|---:|---:|---|---:|---:|:---:|",
            ]
            for _, r in msub.iterrows():
                lines.append(
                    f"| {r['contrast']} | {int(r['n_tasks'])} | {r['mean_a']:.4f} | "
                    f"{r['mean_b']:.4f} | {r['mean_diff']:+.4f} | "
                    f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | "
                    f"{r['cliffs_delta']:+.3f} | {r['p_holm']:.4g} | "
                    f"{'yes' if r['significant_0.05'] else 'no'} |"
                )
            if msub["low_power"].any():
                lines.append("")
                lines.append(
                    "> n<6 tasks: exact two-sided Wilcoxon cannot reach p<0.05; "
                    "treat this metric as descriptive (CI + effect size only)."
                )
            lines.append("")
    return "\n".join(lines)


def _fold_cluster_ci(values: np.ndarray, folds: np.ndarray, n: int = 10000,
                     seed: int = 0) -> tuple[float, float]:
    """Bootstrap over fold clusters; average all runs inside a resampled fold."""
    uniq = np.unique(folds)
    if len(uniq) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = np.empty(n)
    for i in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        vals = np.concatenate([values[folds == p] for p in pick])
        means[i] = vals.mean()
    lo, hi = np.quantile(means, [0.025, 0.975])
    return (float(lo), float(hi))


def fed_descriptive(raw_fed: str, out: str) -> pd.DataFrame:
    df = pd.read_csv(raw_fed)
    df = df[df["protocol"] == "fed"].copy() if "protocol" in df.columns else df.copy()
    metric_keys = [k for k, _, _ in METRICS if k in df.columns]
    # Federated folds are held-out vehicles; fall back to task_id if needed.
    if "fold" in df.columns:
        fold_col = "fold"
    elif "test_vehicle" in df.columns:
        fold_col = "test_vehicle"
    else:
        fold_col = "task_id"
    by_fold = df.groupby([fold_col, "method"], as_index=False)[metric_keys].mean()
    by_fold = by_fold.rename(columns={fold_col: "fold"})
    os.makedirs(out, exist_ok=True)
    by_fold.to_csv(os.path.join(out, "fed_by_fold.csv"), index=False)

    rows = []
    present = set(df["method"])
    methods = [m for m in FED_METHOD_ORDER if m in present]
    methods += sorted(present - set(methods))
    for method in methods:
        sub = df[df["method"] == method]
        for metric in metric_keys:
            vals = sub[metric].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                continue
            fsub = sub.dropna(subset=[metric])
            lo, hi = _fold_cluster_ci(
                fsub[metric].to_numpy(dtype=float),
                fsub[fold_col].astype(str).to_numpy(),
            )
            n_folds = fsub[fold_col].nunique()
            rows.append({
                "method": method,
                "metric": metric,
                "metric_name": METRIC_NAMES[metric],
                "higher_better": HIGHER_BETTER[metric],
                "n_runs": len(vals),
                "n_folds": n_folds,
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else float("nan"),
                "ci_lo": lo,
                "ci_hi": hi,
            })
    desc = pd.DataFrame(rows)
    desc.to_csv(os.path.join(out, "fed_desc.csv"), index=False)
    with open(os.path.join(out, "fed_desc.md"), "w", encoding="utf-8") as f:
        f.write(_fed_md(desc))
    return desc


def _fed_md(desc: pd.DataFrame) -> str:
    lines = [
        "# C7 federated descriptive summary",
        "",
        "Descriptive only: no p-values. CI is a fold-cluster bootstrap",
        "(4 folds resampled with replacement; seeds averaged inside a fold).",
        "The fold, not the run, is the independent unit.",
        "",
        "| method | metric | runs | folds | mean | std | 95% CI |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for _, r in desc.iterrows():
        nf = "" if not np.isfinite(r["n_folds"]) else str(int(r["n_folds"]))
        lines.append(
            f"| {r['method']} | {r['metric_name']} | {int(r['n_runs'])} | {nf} | "
            f"{r['mean']:.4f} | {r['std']:.4f} | "
            f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="results_coupling_user/raw.csv",
                    help="coupling raw.csv (coupled / lovo / loafo rows)")
    ap.add_argument("--raw-fed", default="results_coupling_user/raw_fed.csv",
                    help="federated raw_fed.csv")
    ap.add_argument("--out", default="tables_c7")
    ap.add_argument("--protocols", default="coupled,lovo",
                    help="comma-separated protocols for paired tests")
    ap.add_argument("--min-tasks", type=int, default=4,
                    help="minimum paired tasks per contrast (default 4)")
    args = ap.parse_args(argv)

    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
    os.makedirs(args.out, exist_ok=True)

    print(f"[coupling] {args.raw} protocols={protocols}")
    stats = coupling_stats(args.raw, protocols, args.out, args.min_tasks)
    print(f"[ok] {len(stats)} contrast rows -> {args.out}/stats_ext.csv")

    if os.path.exists(args.raw_fed):
        print(f"[fed] {args.raw_fed}")
        desc = fed_descriptive(args.raw_fed, args.out)
        print(f"[ok] {len(desc)} descriptive rows -> {args.out}/fed_desc.csv")
    else:
        print(f"[skip] federated file not found: {args.raw_fed}")


if __name__ == "__main__":
    main()
