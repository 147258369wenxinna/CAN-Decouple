"""Analyze one C6 ablation group against a matched control run.

Pairs rows by (task_id, method) and reports per-task deltas plus direction
stability.  Intended for single-seed ablations: no significance claims.

Example
-------
python analyze_c6.py --control results_abl_ctrl/raw.csv \
    --abl results_abl_n64/raw.csv --name n_ids=64 \
    --out-md docs/w2/C6_A_n64.md --out-csv docs/w2/C6_A_n64.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = [
    ("auc", "clean AUC", True),
    ("f1_src", "F1@src", True),
    ("ece", "ECE", False),
    ("ece_bal", "ECE-balanced", False),
    ("ece_raw", "ECE-raw", False),
    ("auc_pgd_010", "PGD AUC (eps=0.10)", True),
    ("asr_pgd_010", "ASR PGD (eps=0.10)", False),
]


def bootstrap_ci(x: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_raw(path: str, protocol: str, seed: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "protocol" in df.columns:
        df = df[df["protocol"] == protocol]
    df = df[df["seed"] == seed]
    if df.empty:
        raise SystemExit(f"no rows for protocol={protocol} seed={seed} in {path}")
    dup = df.duplicated(["task_id", "method"])
    if dup.any():
        raise SystemExit(f"duplicate task-method rows in {path}: {int(dup.sum())}")
    return df


def pair_frames(ctrl: pd.DataFrame, abl: pd.DataFrame) -> pd.DataFrame:
    keep = ["task_id", "test_vehicle", "test_family", "method"] + [m for m, _, _ in METRICS]
    merged = ctrl[keep].merge(
        abl[keep], on=["task_id", "test_vehicle", "test_family", "method"],
        suffixes=("_ctrl", "_abl"), how="inner",
    )
    if merged.empty:
        raise SystemExit("no matched task-method pairs between control and ablation")
    return merged


def summarize(merged: pd.DataFrame, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    per_task_rows = []
    for method in sorted(merged["method"].unique()):
        sub = merged[merged["method"] == method]
        for metric, label, higher_better in METRICS:
            c = sub[f"{metric}_ctrl"].to_numpy(dtype=float)
            a = sub[f"{metric}_abl"].to_numpy(dtype=float)
            d = a - c
            finite = np.isfinite(d)
            d = d[finite]
            if len(d) == 0:
                continue
            ci_lo, ci_hi = bootstrap_ci(d)
            frac_pos = float((d > 0).mean())
            frac_neg = float((d < 0).mean())
            mean_d = float(d.mean())
            med_d = float(np.median(d))
            direction = "+" if med_d > 0 else "-" if med_d < 0 else "0"
            stable = max(frac_pos, frac_neg) >= 0.70 and direction != "0"
            rows.append({
                "group": name, "method": method, "metric": metric,
                "metric_label": label, "higher_better": higher_better,
                "n_tasks": int(len(d)), "control_mean": float(c[finite].mean()),
                "abl_mean": float(a[finite].mean()), "mean_delta": mean_d,
                "median_delta": med_d, "frac_pos": frac_pos, "frac_neg": frac_neg,
                "ci_low": ci_lo, "ci_high": ci_hi,
                "direction": direction, "direction_stable_70pct": stable,
            })
            for _, r in sub.iterrows():
                cv, av = float(r[f"{metric}_ctrl"]), float(r[f"{metric}_abl"])
                per_task_rows.append({
                    "group": name, "task_id": r["task_id"], "method": method,
                    "metric": metric, "control": cv, "ablation": av,
                    "delta": av - cv,
                })
    return pd.DataFrame(rows), pd.DataFrame(per_task_rows)


def vehicle_summary(merged: pd.DataFrame, name: str) -> pd.DataFrame:
    """Per-vehicle deltas; concentrated effects are invisible in task medians."""
    rows = []
    key_metrics = ["auc", "f1_src", "ece", "ece_bal", "auc_pgd_010", "asr_pgd_010"]
    labels = {m: label for m, label, _ in METRICS}
    for method in sorted(merged["method"].unique()):
        for vehicle in sorted(merged["test_vehicle"].unique()):
            sub = merged[(merged["method"] == method) &
                         (merged["test_vehicle"] == vehicle)]
            if sub.empty:
                continue
            for metric in key_metrics:
                d = (sub[f"{metric}_abl"] - sub[f"{metric}_ctrl"]).to_numpy(dtype=float)
                d = d[np.isfinite(d)]
                if len(d) == 0:
                    continue
                rows.append({
                    "group": name, "method": method, "test_vehicle": vehicle,
                    "metric": metric, "metric_label": labels[metric],
                    "n_tasks": int(len(d)),
                    "control_mean": float(sub[f"{metric}_ctrl"].mean()),
                    "abl_mean": float(sub[f"{metric}_abl"].mean()),
                    "mean_delta": float(d.mean()),
                    "median_delta": float(np.median(d)),
                    "frac_pos": float((d > 0).mean()),
                    "frac_neg": float((d < 0).mean()),
                    "n_abs_ge_0.01": int((np.abs(d) >= 0.01).sum()),
                    "n_abs_ge_0.02": int((np.abs(d) >= 0.02).sum()),
                })
    return pd.DataFrame(rows)


def at_effect(merged: pd.DataFrame, name: str) -> pd.DataFrame:
    """AT effect = AT method - non-AT counterpart, per task, in each run."""
    pairs = [("erm", "dann_at", "dann_at - erm"),
             ("erm_at", "dann_at", "dann_at - erm_at")]
    rows = []
    for base, at, label in pairs:
        b = merged[merged["method"] == base]
        a = merged[merged["method"] == at]
        if b.empty or a.empty:
            continue
        m = b.merge(a, on=["task_id", "test_vehicle", "test_family"],
                    suffixes=("_base", "_at"))
        for metric, mlabel, higher_better in METRICS:
            dc = m[f"{metric}_ctrl_at"] - m[f"{metric}_ctrl_base"]
            da = m[f"{metric}_abl_at"] - m[f"{metric}_abl_base"]
            diff = da - dc
            diff = diff[np.isfinite(diff)]
            if len(diff) == 0:
                continue
            ci_lo, ci_hi = bootstrap_ci(diff.to_numpy(dtype=float))
            rows.append({
                "group": name, "at_pair": label, "metric": metric,
                "metric_label": mlabel, "n_tasks": int(len(diff)),
                "at_effect_control": float(np.nanmean(dc)),
                "at_effect_ablation": float(np.nanmean(da)),
                "delta_of_at_effect": float(diff.mean()),
                "ci_low": ci_lo, "ci_high": ci_hi,
                "sign_control": "+" if np.nanmean(dc) > 0 else "-",
                "sign_ablation": "+" if np.nanmean(da) > 0 else "-",
                "sign_preserved": bool(np.sign(np.nanmean(dc)) == np.sign(np.nanmean(da))),
            })
    return pd.DataFrame(rows)


def fmt(x: float, nd: int = 4) -> str:
    if not np.isfinite(x):
        return "nan"
    return f"{x:.{nd}f}"


def write_md(summary: pd.DataFrame, vehicle: pd.DataFrame, at: pd.DataFrame,
             name: str, n_pairs: int, out: Path,
             control_path: str, abl_path: str) -> None:
    lines = [f"# C6 消融 · {name}", ""]
    lines += [f"- 对照：`{control_path}`", f"- 消融：`{abl_path}`",
              f"- 配对任务-方法行：{n_pairs}", "- 1 seed，仅看方向稳定性，不做显著性宣称。", ""]
    lines += ["## 1. 逐方法主指标", "",
              "| 方法 | 指标 | 对照均值 | 消融均值 | 中位 Δ | 均值 Δ | 正/负任务 | 70% 同向 | bootstrap 95% CI |",
              "|---|---|---:|---:|---:|---:|---:|:---:|---|"]
    for _, r in summary.iterrows():
        if r["metric"] not in ("auc", "f1_src", "ece", "ece_bal", "auc_pgd_010"):
            continue
        lines.append(
            f"| {r['method']} | {r['metric_label']} | {fmt(r['control_mean'])} | "
            f"{fmt(r['abl_mean'])} | {fmt(r['median_delta'], 5)} | {fmt(r['mean_delta'], 5)} | "
            f"{r['frac_pos']:.0%} / {r['frac_neg']:.0%} | "
            f"{'是' if r['direction_stable_70pct'] else '否'} | "
            f"[{fmt(r['ci_low'], 5)}, {fmt(r['ci_high'], 5)}] |")
    lines += ["", "> ECE 越低越好；ECE 行的正 Δ 表示消融后校准变差。", ""]

    if not vehicle.empty:
        lines += ["## 2. 按车型拆解（均值 Δ）", "",
                  "集中型效应会被 28 任务中位数掩盖，因此单列按车型的结果。", ""]
        for method in sorted(vehicle["method"].unique()):
            lines += [f"**{method}**", "",
                      "| 车型 | Δ clean AUC | Δ F1@src | Δ ECE | Δ PGD AUC | Δ ASR PGD |",
                      "|---|---:|---:|---:|---:|---:|"]
            for veh in sorted(vehicle["test_vehicle"].unique()):
                sub = vehicle[(vehicle["method"] == method) &
                              (vehicle["test_vehicle"] == veh)]
                vals = {}
                for metric in ["auc", "f1_src", "ece", "auc_pgd_010", "asr_pgd_010"]:
                    r = sub[sub["metric"] == metric]
                    vals[metric] = float(r["mean_delta"].iloc[0]) if not r.empty else float("nan")
                short = veh.split("-")[-1]
                lines.append(
                    f"| {short} | {fmt(vals['auc'], 5)} | {fmt(vals['f1_src'], 5)} | "
                    f"{fmt(vals['ece'], 5)} | {fmt(vals['auc_pgd_010'], 5)} | "
                    f"{fmt(vals['asr_pgd_010'], 5)} |")
            lines.append("")

    if not at.empty:
        lines += ["## 3. AT 效应是否保号", "",
                  "| AT 对照 | 指标 | 对照 AT 效应 | 消融 AT 效应 | 保号 | 效应差 95% CI |",
                  "|---|---|---:|---:|:---:|---|"]
        for _, r in at.iterrows():
            if r["metric"] not in ("auc", "auc_pgd_010", "asr_pgd_010"):
                continue
            lines.append(
                f"| {r['at_pair']} | {r['metric_label']} | {fmt(r['at_effect_control'], 5)} | "
                f"{fmt(r['at_effect_ablation'], 5)} | {'是' if r['sign_preserved'] else '否'} | "
                f"[{fmt(r['ci_low'], 5)}, {fmt(r['ci_high'], 5)}] |")
        lines.append("")
    lines += ["## 4. 判定", ""]
    key = summary[(summary["metric"].isin(["auc", "auc_pgd_010"]))]
    if key.empty:
        lines.append("- 无可用主指标。")
    else:
        stable = key[key["direction_stable_70pct"]]
        lines.append(f"- 主指标（clean AUC / PGD AUC）共 {len(key)} 个方法-指标组合，"
                     f"其中 {len(stable)} 个达到「≥70% 任务同向」。")
        if len(stable) == 0:
            lines.append("- 全任务层面：该因素对主指标没有稳定方向；"
                         "但这可能由「效应集中在少数车型」造成，需看下一行。")
        else:
            lines.append("- 全任务层面：该因素在部分主指标上有稳定方向。")
        if not vehicle.empty:
            conc = vehicle[
                vehicle["metric"].isin(["auc", "auc_pgd_010"])
                & (vehicle["mean_delta"].abs() >= 0.02)
                & (vehicle[["frac_pos", "frac_neg"]].max(axis=1) >= 0.70)
            ]
            if conc.empty:
                lines.append("- 按车型：没有「|均值 Δ|≥0.02 且 ≥70% 任务同向」的单元，"
                             "效应分散或可忽略。")
            else:
                cells = "; ".join(
                    f"{r['test_vehicle'].split('-')[-1]}/{r['method']}/{r['metric_label']} "
                    f"Δ={r['mean_delta']:+.4f}"
                    for _, r in conc.iterrows())
                lines.append(f"- 按车型：存在集中效应（{cells}）。"
                             "写作时应按车型解释，而不是笼统说‘不敏感’。")
        lines.append("- 结论仍以方向性为主；主结论由 5-seed 主实验支撑，本组不做显著性宣称。")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True)
    ap.add_argument("--abl", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--protocol", default="coupled")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-per-task", default="")
    args = ap.parse_args()

    ctrl = load_raw(args.control, args.protocol, args.seed)
    abl = load_raw(args.abl, args.protocol, args.seed)
    merged = pair_frames(ctrl, abl)
    summary, per_task = summarize(merged, args.name)
    vehicle = vehicle_summary(merged, args.name)
    at = at_effect(merged, args.name)

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_csv, index=False)
    vehicle_path = Path(args.out_csv).with_name(Path(args.out_csv).stem + "_vehicle.csv")
    vehicle.to_csv(vehicle_path, index=False)
    if args.out_per_task:
        per_task.to_csv(args.out_per_task, index=False)
    if not at.empty:
        at_path = Path(args.out_csv).with_name(Path(args.out_csv).stem + "_at.csv")
        at.to_csv(at_path, index=False)
    write_md(summary, vehicle, at, args.name, len(merged), out_md,
             args.control, args.abl)
    print(f"[ok] {len(merged)} matched rows, {len(summary)} summary rows -> {out_md}")
    print(summary[summary["metric"].isin(["auc", "f1_src", "ece", "ece_bal", "auc_pgd_010"])]
          [["method", "metric", "mean_delta", "median_delta", "frac_pos",
            "direction_stable_70pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
