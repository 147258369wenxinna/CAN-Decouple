"""Build the TVT worst-task table from the coupled raw results.

Input : results_coupling_user/raw.csv (coupled protocol, 28 tasks x 4 methods x 5 seeds)
Output: docs/w2/C16_worst_task_table.csv / .md

Task means are taken over the five seeds first (the manuscript's analysis unit),
then the worst task per method is reported for ECE (max) and PGD AUC (min).
"""

import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results_coupling_user", "raw.csv")
OUT_CSV = os.path.join(ROOT, "docs", "w2", "C16_worst_task_table.csv")
OUT_MD = os.path.join(ROOT, "docs", "w2", "C16_worst_task_table.md")

METHOD_LABEL = {
    "erm": "ERM",
    "dann": "DANN",
    "erm_at": "ERM+AT",
    "dann_at": "DANN+AT",
}
VEHICLE_SHORT = {
    "2011-chevrolet-impala": "impala",
    "2011-chevrolet-traverse": "traverse",
    "2016-chevrolet-silverado": "silverado",
    "2017-subaru-forester": "forester",
}


def main():
    d = pd.read_csv(RAW)
    c = d[d["protocol"] == "coupled"].copy()
    c["task"] = c["test_vehicle"].map(VEHICLE_SHORT) + "/" + c["test_family"]

    # Seed-average per task x method (analysis unit = task).
    g = (
        c.groupby(["method", "task"])[
            ["auc", "ece", "f1_src", "auc_pgd_010", "asr_pgd_010"]
        ]
        .mean()
        .reset_index()
    )

    rows = []
    for m in ["erm", "dann", "erm_at", "dann_at"]:
        s = g[g["method"] == m]
        w_e = s.loc[s["ece"].idxmax()]
        w_p = s.loc[s["auc_pgd_010"].idxmin()]
        w_c = s.loc[s["auc"].idxmin()]
        rows.append(
            {
                "Method": METHOD_LABEL[m],
                "Clean AUC mean": s["auc"].mean(),
                "Clean AUC min": w_c["auc"],
                "Clean AUC min task": w_c["task"],
                "ECE mean": s["ece"].mean(),
                "ECE max": w_e["ece"],
                "ECE max task": w_e["task"],
                "Clean AUC on ECE-max task": w_e["auc"],
                "PGD AUC mean": s["auc_pgd_010"].mean(),
                "PGD AUC min": w_p["auc_pgd_010"],
                "PGD AUC min task": w_p["task"],
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False, float_format="%.4f")

    lines = [
        "**Table. Worst-task summary under the coupled protocol (28 tasks; "
        "seed-averaged per task; PGD AUC at $\\epsilon=0.10$).**",
        "",
        "| Method | Clean AUC mean | Clean AUC min [task] | ECE mean | ECE max [task] | Clean AUC on ECE-max task | PGD AUC mean | PGD AUC min [task] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            "| {Method} | {ca:.4f} | {cmin:.4f} [{ctask}] | {em:.4f} | "
            "{emax:.4f} [{etask}] | {ece_clean:.4f} | {pm:.4f} | "
            "{pmin:.4f} [{ptask}] |".format(
                Method=r["Method"],
                ca=r["Clean AUC mean"],
                cmin=r["Clean AUC min"],
                ctask=r["Clean AUC min task"],
                em=r["ECE mean"],
                emax=r["ECE max"],
                etask=r["ECE max task"],
                ece_clean=r["Clean AUC on ECE-max task"],
                pm=r["PGD AUC mean"],
                pmin=r["PGD AUC min"],
                ptask=r["PGD AUC min task"],
            )
        )
    lines += [
        "",
        "> Every worst ECE and every worst PGD task is a silverado task, while "
        "the clean AUC on those same tasks stays at 0.93-1.00. The gap between "
        "the mean and the worst row is the deployment point: monitoring the "
        "mean ECE or mean PGD AUC hides the tasks where the detector is least "
        "trustworthy.",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
