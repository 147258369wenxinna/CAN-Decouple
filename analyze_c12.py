"""Paired boundary-purge sensitivity check (C12).

Compares seed-0 raw rows from the no-purge control and the --boundary-purge
arm on the same machine.  Unit of analysis is the task; both arms share the
same (protocol, task_id, method, seed) key, so this is a paired difference.
"""

import argparse
import os

import numpy as np
import pandas as pd

KEYS = ["protocol", "task_id", "method", "seed"]
METRICS = [
    "auc", "auc_src", "f1_src", "f1_src_src", "ece", "ece_bal",
    "auc_pgd_005", "auc_pgd_010", "auc_pgd_020",
    "auc_fgsm_010", "asr_pgd_010", "asr_fgsm_010",
]
THRESH = 0.005


def load(path):
    df = pd.read_csv(path)
    return df[df["seed"] == 0].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results_c12_base/raw.csv")
    ap.add_argument("--purge", default="results_c12_purge/raw.csv")
    ap.add_argument("--out", default="results_c12_purge/paired_delta.csv")
    args = ap.parse_args()

    base, purge = load(args.base), load(args.purge)
    m = base.merge(purge, on=KEYS, suffixes=("_base", "_purge"),
                   how="inner", validate="one_to_one")
    print(f"[rows] base={len(base)} purge={len(purge)} paired={len(m)}")
    for proto in ("coupled", "lovo"):
        n = int((m["protocol"] == proto).sum())
        print(f"  {proto}: {n} paired rows "
              f"({m[m.protocol == proto].task_id.nunique()} tasks x "
              f"{m[m.protocol == proto].method.nunique()} methods)")

    rows = []
    for proto in ("coupled", "lovo"):
        d = m[m["protocol"] == proto]
        for method in sorted(d["method"].unique()):
            dm = d[d["method"] == method]
            for met in METRICS:
                if f"{met}_base" not in dm:
                    continue
                delta = (dm[f"{met}_purge"] - dm[f"{met}_base"]).to_numpy()
                delta = delta[np.isfinite(delta)]
                rows.append({
                    "protocol": proto, "method": method, "metric": met,
                    "n": len(delta),
                    "mean_delta": float(np.mean(delta)),
                    "median_delta": float(np.median(delta)),
                    "max_abs_delta": float(np.max(np.abs(delta))),
                    "n_over_0.005": int(np.sum(np.abs(delta) > THRESH)),
                })
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)

    pd.set_option("display.width", 160)
    for met in ("auc", "auc_pgd_010", "ece", "f1_src"):
        sub = out[out["metric"] == met]
        if len(sub):
            print(f"\n[{met}] (purge - base, seed 0)")
            print(sub[["protocol", "method", "mean_delta", "median_delta",
                       "max_abs_delta", "n_over_0.005"]]
                  .to_string(index=False, float_format=lambda x: f"{x:+.5f}"))

    # Window-count change, for the record.
    if "n_train_base" in m and "n_train_purge" in m:
        d = m.assign(dn=m["n_train_purge"] - m["n_train_base"],
                     dv=m["n_val_purge"] - m["n_val_base"])
        print("\n[window-count change] "
              f"train min/max {d.dn.min():+d}/{d.dn.max():+d}; "
              f"val min/max {d.dv.min():+d}/{d.dv.max():+d}")

    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
