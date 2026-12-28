"""Paper figures from the tables written by aggregate.py.

Usage
    python3 make_figs.py --tables results_coupling/tables \
        --out docs/w2/figs --fmt pdf

Figures (numbering follows the manuscript, not the C7 draft)
    fig1_cell_auc      2x2 cells: clean AUC and PGD-AUC, error bars across tasks
    fig2_coupling      gen_gap vs rob_gap, coupled protocol only
    fig3_task_heatmap  test vehicle x attack family PGD-AUC
    fig4_calibration   per-task scatter, raw vs temperature-scaled ECE
    fig5_fed           federated PGD-AUC (left) and ECE (right)

Note: manuscript Fig. 4 is the federated figure and Fig. 5 is calibration.
The file names keep the C7 order (fig4 = calibration, fig5 = fed); map by
content when placing into LaTeX.

All PDFs use embedded TrueType fonts (pdf.fonttype=42), which IEEE requires;
matplotlib's default Type 3 fonts are not accepted.
"""

from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams.update({
    "pdf.fonttype": 42,          # TrueType, IEEE-acceptable
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "savefig.dpi": 300,
})

METHOD_ORDER = ["erm", "dann", "erm_at", "dann_at"]
LABEL = {
    "erm": "ERM", "dann": "DANN",
    "erm_at": "ERM+AT", "dann_at": "DANN+AT",
    "fedavg": "FedAvg", "fedprox": "FedProx",
    "fedavg_at": "FedAvg+AT", "fedprox_at": "FedProx+AT",
}
COLOR = {
    "erm": "#4C72B0", "dann": "#DD8452",
    "erm_at": "#55A868", "dann_at": "#C44E52",
    "fedavg": "#4C72B0", "fedprox": "#DD8452",
    "fedavg_at": "#55A868", "fedprox_at": "#C44E52",
}
MARKER = {"erm": "o", "dann": "s", "erm_at": "^", "dann_at": "D"}
VEHICLES = ["impala", "traverse", "silverado", "forester"]
VEH_LABEL = {"impala": "Impala", "traverse": "Traverse",
             "silverado": "Silverado", "forester": "Forester"}
VEH_COLOR = {"impala": "#4C72B0", "traverse": "#DD8452",
             "silverado": "#C44E52", "forester": "#55A868"}
FAMILIES = ["dos", "fuzzy", "rpm", "gear", "speed", "interval", "standstill"]


def _read(path: str) -> pd.DataFrame | None:
    return pd.read_csv(path) if os.path.exists(path) else None


def _save(fig, out: str, name: str, fmt: str) -> None:
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{name}.{fmt}")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {path}")


def fig_cells(per_task: pd.DataFrame, out: str, fmt: str) -> None:
    """2x2 cells with clean AUC and PGD-AUC; whiskers = std across tasks."""
    if per_task is None or per_task.empty:
        print("[skip] fig1: no per-task table")
        return
    sub = per_task[per_task["method"].isin(METHOD_ORDER)].copy()
    if sub.empty:
        print("[skip] fig1: no 2x2 methods")
        return
    g = sub.groupby("method")[["auc", "auc_pgd_010"]]
    mean = g.mean().reindex(METHOD_ORDER)
    std = g.std(ddof=1).reindex(METHOD_ORDER)
    x = np.arange(len(mean))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.1, 3.4))
    ax.bar(x - w / 2, mean["auc"], w, yerr=std["auc"], capsize=2,
           label="Clean AUC", color="#4C72B0", error_kw={"lw": 0.8})
    ax.bar(x + w / 2, mean["auc_pgd_010"], w, yerr=std["auc_pgd_010"],
           capsize=2, label="PGD AUC ($\\epsilon$ = 0.10)", color="#C44E52",
           error_kw={"lw": 0.8})
    for i in range(len(mean)):
        ax.text(i - w / 2, mean["auc"].iloc[i] + 0.015,
                f"{mean['auc'].iloc[i]:.3f}", ha="center", fontsize=7)
        ax.text(i + w / 2, mean["auc_pgd_010"].iloc[i] + 0.015,
                f"{mean['auc_pgd_010'].iloc[i]:.3f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL.get(m, m) for m in mean.index])
    ax.set_ylabel("AUC")
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="y", alpha=0.3)
    _save(fig, out, "fig1_cell_auc", fmt)


def fig_coupling(per_task: pd.DataFrame, out: str, fmt: str) -> None:
    """gen_gap vs rob_gap, coupled protocol only (one point per task/method)."""
    if per_task is None or per_task.empty:
        print("[skip] fig2: no per-task table")
        return
    fig, ax = plt.subplots(figsize=(3.5, 3.7))
    for m in METHOD_ORDER:
        sub = per_task[per_task["method"] == m]
        if sub.empty:
            continue
        ax.scatter(sub["gen_gap"], sub["rob_gap_010"], s=20, alpha=0.75,
                   marker=MARKER[m], label=LABEL[m], color=COLOR[m],
                   edgecolors="none")
    ax.axhline(0, color="k", lw=0.6, alpha=0.4)
    ax.axvline(0, color="k", lw=0.6, alpha=0.4)
    ax.set_xlabel("Generalization gap  (AUC$_{src}$ $-$ AUC$_{tgt}$)")
    ax.set_ylabel("Robustness gap  (AUC $-$ PGD AUC)")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.18))
    ax.grid(alpha=0.25)
    _save(fig, out, "fig2_coupling", fmt)


def fig_heatmap(per_task: pd.DataFrame, out: str, fmt: str) -> None:
    """Test vehicle x attack family PGD-AUC heatmap (ERM)."""
    if per_task is None or per_task.empty:
        print("[skip] fig3: no per-task table")
        return
    sub = per_task[per_task["method"] == "erm"].copy()
    if sub.empty:
        print("[skip] fig3: no ERM rows")
        return
    sub[["vehicle", "family"]] = sub["task_id"].str.extract(
        r"test=([^|]+)\|family=(.+)"
    )
    grid = np.full((len(VEHICLES), len(FAMILIES)), np.nan)
    for i, v in enumerate(VEHICLES):
        for j, f in enumerate(FAMILIES):
            hit = sub[(sub["vehicle"] == v) & (sub["family"] == f)]
            if not hit.empty:
                grid[i, j] = float(hit["auc_pgd_010"].mean())
    if np.all(~np.isfinite(grid)):
        print("[skip] fig3: task ids do not parse")
        return
    vmin, vmax = 0.70, 1.00
    fig, ax = plt.subplots(figsize=(7.1, 3.0))
    im = ax.imshow(grid, vmin=vmin, vmax=vmax, cmap="viridis", aspect="auto")
    ax.set_xticks(np.arange(len(FAMILIES)))
    ax.set_xticklabels(FAMILIES, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(VEHICLES)))
    ax.set_yticklabels([VEH_LABEL[v] for v in VEHICLES])
    mid = (vmin + vmax) / 2
    for i in range(len(VEHICLES)):
        for j in range(len(FAMILIES)):
            if np.isfinite(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center",
                        color="w" if grid[i, j] < mid else "k", fontsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("PGD AUC ($\\epsilon$ = 0.10)")
    cb.ax.tick_params(labelsize=7)
    _save(fig, out, "fig3_task_heatmap", fmt)


def fig_calibration(per_task: pd.DataFrame, out: str, fmt: str) -> None:
    """Per-task scatter: ECE-raw (T=1) vs temperature-scaled ECE."""
    if per_task is None or per_task.empty:
        print("[skip] fig4: no per-task table")
        return
    if "ece_raw" not in per_task:
        print("[skip] fig4: per-task table has no ece_raw column")
        return
    sub = per_task[per_task["method"].isin(METHOD_ORDER)].copy()
    sub[["vehicle", "family"]] = sub["task_id"].str.extract(
        r"test=([^|]+)\|family=(.+)"
    )
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    lim = [0, 0.55]
    ax.plot(lim, lim, ls="--", lw=0.8, color="0.4", zorder=1)
    markers = ["o", "s", "^", "D"]
    for k, v in enumerate(VEHICLES):
        s = sub[sub["vehicle"] == v]
        if s.empty:
            continue
        ax.scatter(s["ece_raw"], s["ece"], s=20, alpha=0.85,
                   color=VEH_COLOR[v], marker=markers[k % len(markers)],
                   label=VEH_LABEL[v], edgecolors="0.2", linewidths=0.3,
                   zorder=2)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("ECE, raw ($T$ = 1)")
    ax.set_ylabel("ECE, temperature-scaled")
    ax.legend(frameon=False, fontsize=7, title="Held-out vehicle",
              title_fontsize=7, loc="upper left")
    ax.grid(alpha=0.25)
    _save(fig, out, "fig4_calibration", fmt)


def fig_fed(main: pd.DataFrame, out: str, fmt: str,
            raw: pd.DataFrame | None = None) -> None:
    """Federated: PGD-AUC (left) and ECE (right), mean +/- std over 20 runs."""
    if raw is not None and not raw.empty and "method" in raw:
        r = raw[raw["method"].astype(str).str.startswith("fed")]
        if not r.empty:
            g = r.groupby("method")[["auc_pgd_010", "ece"]]
            st = g.agg(["mean", "std"])
            sub = pd.DataFrame({
                "method": st.index,
                "auc_pgd_010_mean": st[("auc_pgd_010", "mean")].values,
                "auc_pgd_010_std": st[("auc_pgd_010", "std")].values,
                "ece_mean": st[("ece", "mean")].values,
                "ece_std": st[("ece", "std")].values,
            })
        else:
            sub = pd.DataFrame()
    elif main is not None and not main.empty:
        sub = main[main["method"].str.startswith("fed")].copy()
    else:
        sub = pd.DataFrame()
    if sub.empty:
        print("[skip] fig5: no fed rows")
        return
    sub["order"] = sub["method"].map({m: i for i, m in enumerate(
        ["fedavg", "fedprox", "fedavg_at", "fedprox_at"])})
    sub = sub.sort_values("order")
    x = np.arange(len(sub))
    labels = [LABEL.get(m, m) for m in sub["method"]]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), sharex=True)
    ax = axes[0]
    ax.bar(x, sub["auc_pgd_010_mean"], 0.6,
           yerr=sub["auc_pgd_010_std"], capsize=2,
           color=[COLOR.get(m, "#4C72B0") for m in sub["method"]],
           error_kw={"lw": 0.8})
    ax.set_ylabel("PGD AUC ($\\epsilon$ = 0.10)")
    ax.set_ylim(0, 1.05)
    ax.set_title("(a) PGD AUC", loc="left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    ax.bar(x, sub["ece_mean"], 0.6, yerr=sub["ece_std"], capsize=2,
           color=[COLOR.get(m, "#4C72B0") for m in sub["method"]],
           error_kw={"lw": 0.8})
    ax.set_ylabel("ECE")
    ax.set_ylim(0, 0.7)
    ax.set_title("(b) ECE", loc="left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
    _save(fig, out, "fig5_fed", fmt)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tables", default="results_coupling/tables")
    ap.add_argument("--fed-tables", default=None,
                    help="default: <tables>/../tables_fed")
    ap.add_argument("--protocol", default="coupled",
                    help="protocol whose per-task table feeds fig1/fig2/fig3/fig4")
    ap.add_argument("--out", default="docs/w2/figs")
    ap.add_argument("--fmt", default="pdf", choices=["pdf", "png"])
    args = ap.parse_args(argv)

    prefix = os.path.join(args.tables, args.protocol)
    per_task = _read(f"{prefix}_per_task.csv")
    if per_task is not None and "protocol" in per_task:
        per_task = per_task[per_task["protocol"] == args.protocol]

    fig_cells(per_task, args.out, args.fmt)
    fig_coupling(per_task, args.out, args.fmt)
    fig_heatmap(per_task, args.out, args.fmt)
    fig_calibration(per_task, args.out, args.fmt)

    fed_dir = args.fed_tables or os.path.join(
        os.path.dirname(args.tables.rstrip("/")), "tables_fed"
    )
    fed_main = _read(os.path.join(fed_dir, "fed_main.csv"))
    fed_raw = _read(os.path.join(os.path.dirname(fed_dir.rstrip("/")),
                                 "raw_fed.csv"))
    fig_fed(fed_main, args.out, args.fmt, raw=fed_raw)


if __name__ == "__main__":
    main()
