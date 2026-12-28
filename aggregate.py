"""Aggregate raw.csv from exp_coupling.py into paper tables and tests.

Outputs (under results_coupling/tables/)
    main.csv      method x metric mean/std over tasks and seeds
    by_cell.csv   2x2 DG x AT cells per protocol (mean AUC / PGD AUC)
    per_task.csv  seed-averaged metric per task (the unit of the paired tests)
    stats.csv     paired Wilcoxon + Holm + Cliff's delta + bootstrap CI
    main.md       human-readable version of main.csv

Usage
    python3 aggregate.py --raw results_coupling/raw.csv --out results_coupling/tables
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from metrics import bootstrap_ci, cliffs_delta, holm, paired_wilcoxon

METRICS = [
    "auc", "f1_src", "f1_oracle", "ece", "ece_bal", "ece_raw", "gen_gap",
    "auc_fgsm_010", "asr_fgsm_010", "auc_pgd_010", "asr_pgd_010",
    "rob_gap_010",
]
PRETTY = {
    "auc": "AUC", "f1_src": "F1@src", "f1_oracle": "F1@oracle",
    "ece": "ECE", "ece_bal": "ECE bal", "ece_raw": "ECE raw",
    "gen_gap": "Gen gap",
    "auc_fgsm_010": "AUC FGSM", "asr_fgsm_010": "ASR FGSM",
    "auc_pgd_010": "AUC PGD", "asr_pgd_010": "ASR PGD",
    "rob_gap_010": "Rob gap",
}
METHOD_ORDER = ["erm", "dann", "erm_at", "dann_at"]
# Six unique pre-registered contrasts, Holm-corrected as a family.
# Fixed 2026-12-06: the list previously repeated dann_at vs dann, leaving
# only five unique pairs while Holm used m=6.
CONTRASTS = [
    ("dann", "erm"), ("erm_at", "erm"), ("dann_at", "dann"),
    ("dann_at", "erm"), ("dann_at", "erm_at"), ("erm_at", "dann"),
]


def _seed_mean(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Average over seeds within each task, so every task is one paired point."""
    keys = ["protocol", "task_id", "method"]
    return df.groupby(keys, as_index=False)[metrics].mean()


def _main_table(per_task: pd.DataFrame) -> pd.DataFrame:
    present = set(per_task["method"].unique())
    ordered = [m for m in METHOD_ORDER if m in present]
    ordered += sorted(present - set(ordered))
    rows = []
    for method in ordered:
        sub = per_task[per_task["method"] == method]
        row = {"method": method, "n_tasks": int(len(sub))}
        for m in METRICS:
            if m not in sub:
                continue
            v = sub[m].to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            row[f"{m}_mean"] = float(v.mean()) if len(v) else np.nan
            row[f"{m}_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _cell_table(per_task: pd.DataFrame) -> pd.DataFrame:
    """DG (erm/dann) x AT (no/yes) cell means for the 2x2 design."""
    name = {
        "erm": ("ERM", "no"), "dann": ("DANN", "no"),
        "erm_at": ("ERM", "yes"), "dann_at": ("DANN", "yes"),
    }
    rows = []
    for method, (dg, at) in name.items():
        sub = per_task[per_task["method"] == method]
        if sub.empty:
            continue
        row = {"dg": dg, "at": at, "method": method, "n": len(sub)}
        for m in ("auc", "auc_pgd_010", "asr_pgd_010", "ece", "ece_bal",
                  "gen_gap"):
            if m in sub:
                row[m] = float(np.nanmean(sub[m].to_numpy(dtype=float)))
        rows.append(row)
    return pd.DataFrame(rows)


def _stats_table(per_task: pd.DataFrame) -> pd.DataFrame:
    wide = per_task.pivot_table(
        index=["protocol", "task_id"], columns="method", values="auc"
    )
    rows, raw_p = [], []
    for a, b in CONTRASTS:
        if a not in wide or b not in wide:
            continue
        sub = wide[[a, b]].dropna()
        if len(sub) < 5:
            continue
        va = sub[a].to_numpy(dtype=float)
        vb = sub[b].to_numpy(dtype=float)
        stat, p = paired_wilcoxon(va, vb)
        diff = va - vb
        lo, hi = bootstrap_ci(diff, n=10000, seed=0)
        rows.append({
            "contrast": f"{a} vs {b}", "metric": "auc",
            "n_tasks": len(sub), "mean_diff": float(diff.mean()),
            "ci_lo": float(lo), "ci_hi": float(hi),
            "wilcoxon_stat": float(stat), "p_raw": float(p),
            "cliffs_delta": float(cliffs_delta(va, vb)),
        })
        raw_p.append(p)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm(np.asarray(raw_p))
        out["significant_0.05"] = out["p_holm"] < 0.05
    return out


def _md(main: pd.DataFrame, cells: pd.DataFrame, stats: pd.DataFrame) -> str:
    lines = ["# Coupling results", "", "## Main (mean ± std over tasks; seeds averaged)", ""]
    head = "| method | " + " | ".join(PRETTY[m] for m in METRICS) + " |"
    lines += [head, "|---|" + "---|" * len(METRICS)]
    for _, r in main.iterrows():
        cells_s = []
        for m in METRICS:
            mu, sd = r.get(f"{m}_mean"), r.get(f"{m}_std")
            cells_s.append("—" if pd.isna(mu) else f"{mu:.3f}±{sd:.3f}")
        lines.append(f"| {r['method']} | " + " | ".join(cells_s) + " |")

    lines += ["", "## 2×2 cells (AUC / PGD AUC / ASR PGD / ECE)", "",
              "| DG | AT | method | AUC | AUC PGD | ASR PGD | ECE |",
              "|---|---|---|---|---|---|---|"]
    for _, r in cells.iterrows():
        lines.append(
            f"| {r['dg']} | {r['at']} | {r['method']} | {r.get('auc', np.nan):.3f} "
            f"| {r.get('auc_pgd_010', np.nan):.3f} "
            f"| {r.get('asr_pgd_010', np.nan):.3f} "
            f"| {r.get('ece', np.nan):.3f} |"
        )

    if not stats.empty:
        lines += ["", "## Paired tests (AUC, Holm-corrected)", "",
                  "| contrast | n | mean diff | 95% CI | p raw | p Holm | Cliff's δ |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in stats.iterrows():
            lines.append(
                f"| {r['contrast']} | {int(r['n_tasks'])} | {r['mean_diff']:+.4f} "
                f"| [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] "
                f"| {r['p_raw']:.4g} | {r['p_holm']:.4g} "
                f"| {r['cliffs_delta']:+.3f} |"
            )
    return "\n".join(lines) + "\n"


def run(raw: str, out: str) -> None:
    df = pd.read_csv(raw)
    missing = [m for m in METRICS if m not in df.columns]
    if missing:
        print(f"[warn] raw.csv lacks {missing}; those columns are skipped")
        metrics = [m for m in METRICS if m in df.columns]
    else:
        metrics = METRICS
    os.makedirs(out, exist_ok=True)

    for protocol, sub in df.groupby("protocol"):
        per_task = _seed_mean(sub, metrics)
        main = _main_table(per_task)
        cells = _cell_table(per_task)
        stats = _stats_table(per_task)
        prefix = os.path.join(out, protocol)
        main.to_csv(f"{prefix}_main.csv", index=False)
        cells.to_csv(f"{prefix}_by_cell.csv", index=False)
        per_task.to_csv(f"{prefix}_per_task.csv", index=False)
        stats.to_csv(f"{prefix}_stats.csv", index=False)
        with open(f"{prefix}_main.md", "w") as f:
            f.write(_md(main, cells, stats))
        print(f"[{protocol}] {len(per_task)} task-method rows -> {prefix}_*.csv")

    # A combined file makes it easy to compare protocols side by side.
    per_task = _seed_mean(df, metrics)
    per_task.to_csv(os.path.join(out, "per_task_all.csv"), index=False)
    print(f"[done] -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="results_coupling/raw.csv")
    ap.add_argument("--out", default="results_coupling/tables")
    args = ap.parse_args(argv)
    run(args.raw, args.out)


if __name__ == "__main__":
    main()
