"""C13: paired fixed-grid vs target-quantile F1@oracle (seed-0 diagnostic)."""
import sys
import numpy as np
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "results_c13_oracle/raw.csv"
df = pd.read_csv(path)
df = df[df["protocol"] == "coupled"].copy()
df["silverado"] = df["test_vehicle"].str.contains("silverado")

METHODS = ["erm", "dann", "erm_at", "dann_at"]
print(f"rows={len(df)} tasks={df['task_id'].nunique()} "
      f"methods={sorted(df['method'].unique())}")

def agg(sub):
    return sub.groupby("method")[["f1_oracle", "f1_oracle_q"]].mean().reindex(METHODS)

print("\n## All 28 coupled tasks (seed 0)")
a = agg(df)
a["delta_q_minus_fixed"] = a["f1_oracle_q"] - a["f1_oracle"]
print(a.round(4).to_markdown())

print("\n## Silverado tasks only")
s = df[df["silverado"]]
b = agg(s)
b["delta_q_minus_fixed"] = b["f1_oracle_q"] - b["f1_oracle"]
print(b.round(4).to_markdown())
print(f"silverado tasks: {s['task_id'].nunique()}")

print("\n## Silverado rpm/gear/standstill/fuzzy per task")
sel = s[s["test_family"].isin(["rpm", "gear", "standstill", "fuzzy"])]
p = sel.pivot_table(index=["test_family"], columns="method",
                    values=["f1_oracle", "f1_oracle_q"])
print(p.round(4).to_markdown())

print("\n## Saturated tasks (fixed-grid F1@oracle < 0.90)")
sat = df[df["f1_oracle"] < 0.90]
print(f"n rows={len(sat)}, tasks={sat['task_id'].nunique()}, "
      f"vehicles={sorted(sat['test_vehicle'].unique())}")
print(sat.groupby("method")[["f1_oracle", "f1_oracle_q"]].agg(["count", "mean"]).round(4).to_markdown())

print("\n## AT effect, paired by task (AT - noAT), fixed vs quantile")
for base, at in [("erm", "erm_at"), ("dann", "dann_at")]:
    piv = df.pivot_table(index="task_id", columns="method",
                         values=["f1_oracle", "f1_oracle_q"])
    d_fixed = piv[("f1_oracle", at)] - piv[("f1_oracle", base)]
    d_q = piv[("f1_oracle_q", at)] - piv[("f1_oracle_q", base)]
    print(f"{at} - {base}: fixed {d_fixed.mean():+.4f} "
          f"(min {d_fixed.min():+.4f}), quantile {d_q.mean():+.4f} "
          f"(min {d_q.min():+.4f}), n={len(d_fixed)}")

print("\n## Score saturation evidence")
print(df.groupby("method")[["score_min", "score_max"]].mean().reindex(METHODS).round(4).to_markdown())
