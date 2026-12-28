"""Cluster-robust sensitivity for the 28 coupled tasks (TVT 12/14 deliverable).

The 28 tasks are not independent: 4 vehicles x 7 attack families.  This script
reports, for the six pre-specified pairwise contrasts and four metrics:

  * task bootstrap CI (iid over 28 tasks; reference),
  * vehicle-cluster bootstrap CI (exact enumeration of 4^4 draws),
  * family-cluster bootstrap CI (Monte Carlo over 7 families),
  * two-way cluster bootstrap CI (vehicle and family multiplicities),
  * cluster-robust (CR1) CIs by vehicle and by family,
  * two-way Cameron-Gelbach-Miller CI,
  * an additive variance decomposition (vehicle / family / residual).

Outputs docs/w2/C16_cluster_sensitivity.csv / .md.
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "main", "raw_coupled_lovo_loafo.csv")
OUT_CSV = os.path.join(ROOT, "results", "revision", "cluster_sensitivity.csv")
OUT_MD = os.path.join(ROOT, "results", "revision", "cluster_sensitivity.md")

VEHICLES = ["2011-chevrolet-impala", "2011-chevrolet-traverse",
            "2016-chevrolet-silverado", "2017-subaru-forester"]
FAMILIES = ["dos", "fuzzy", "gear", "interval", "rpm", "speed", "standstill"]
CONTRASTS = [
    ("DANN - ERM", "dann", "erm"),
    ("ERM+AT - ERM", "erm_at", "erm"),
    ("DANN+AT - DANN", "dann_at", "dann"),
    ("DANN+AT - ERM", "dann_at", "erm"),
    ("DANN+AT - ERM+AT", "dann_at", "erm_at"),
    ("ERM+AT - DANN", "erm_at", "dann"),
]
METRICS = [
    ("clean AUC", "auc"),
    ("PGD AUC", "auc_pgd_010"),
    ("ECE", "ece"),
    ("F1@src", "f1_src"),
    ("ASR", "asr_pgd_010"),
]
N_BOOT = 20000
RNG = np.random.default_rng(20261214)


def pct_ci(samples, lo=2.5, hi=97.5):
    return np.percentile(samples, [lo, hi])


def task_bootstrap(d, n=N_BOOT):
    idx = RNG.integers(0, len(d), size=(n, len(d)))
    return pct_ci(d[idx].mean(axis=1))


def vehicle_bootstrap_exact(d, veh_idx):
    """Enumerate all 4^4 vehicle draws; each vehicle carries its 7 families."""
    g = len(VEHICLES)
    sums = np.array([d[veh_idx == v].sum() for v in range(g)])
    n_task = len(d)
    means = []
    for draw in range(g ** g):
        c = np.zeros(g, dtype=int)
        x = draw
        for _ in range(g):
            c[x % g] += 1
            x //= g
        means.append(float((c * sums).sum() / n_task))
    return pct_ci(np.asarray(means))


def family_bootstrap(d, fam_idx, n=N_BOOT):
    g = len(FAMILIES)
    sums = np.array([d[fam_idx == f].sum() for f in range(g)])
    n_task = len(d)
    counts = RNG.multinomial(g, np.ones(g) / g, size=n)
    means = (counts * sums).sum(axis=1) / n_task
    return pct_ci(means)


def twoway_bootstrap(d, veh_idx, fam_idx, n=N_BOOT):
    gv, gf = len(VEHICLES), len(FAMILIES)
    cv = RNG.multinomial(gv, np.ones(gv) / gv, size=n)
    cf = RNG.multinomial(gf, np.ones(gf) / gf, size=n)
    w = cv[:, veh_idx] * cf[:, fam_idx]
    means = (w * d).sum(axis=1) / w.sum(axis=1)
    return pct_ci(means)


def cr1_ci(d, groups, n_groups):
    n = len(d)
    dbar = d.mean()
    u = d - dbar
    s = np.array([u[groups == g].sum() for g in range(n_groups)])
    var = (n_groups / (n_groups - 1)) * (s ** 2).sum() / n ** 2
    t = stats.t.ppf(0.975, n_groups - 1)
    return dbar - t * np.sqrt(var), dbar + t * np.sqrt(var)


def cgm_ci(d, veh_idx, fam_idx):
    n = len(d)
    dbar = d.mean()
    u = d - dbar
    sv = np.array([u[veh_idx == g].sum() for g in range(len(VEHICLES))])
    sf = np.array([u[fam_idx == g].sum() for g in range(len(FAMILIES))])
    v_veh = (len(VEHICLES) / (len(VEHICLES) - 1)) * (sv ** 2).sum() / n ** 2
    v_fam = (len(FAMILIES) / (len(FAMILIES) - 1)) * (sf ** 2).sum() / n ** 2
    v_het = (u ** 2).sum() / n ** 2
    var = max(v_veh + v_fam - v_het, v_veh, v_fam)
    df = min(len(VEHICLES), len(FAMILIES)) - 1
    t = stats.t.ppf(0.975, df)
    return dbar - t * np.sqrt(var), dbar + t * np.sqrt(var)


def variance_decomposition(d, veh_idx, fam_idx):
    grand = d.mean()
    ss_v = sum(((d[veh_idx == v].mean() - grand) ** 2) * (veh_idx == v).sum()
               for v in range(len(VEHICLES)))
    ss_f = sum(((d[fam_idx == f].mean() - grand) ** 2) * (fam_idx == f).sum()
               for f in range(len(FAMILIES)))
    ss_tot = ((d - grand) ** 2).sum()
    ss_res = max(ss_tot - ss_v - ss_f, 0.0)
    return ss_v / ss_tot, ss_f / ss_tot, ss_res / ss_tot


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Cluster-robust sensitivity (Table S19).")
    ap.add_argument("--raw", default=RAW)
    ap.add_argument("--out-csv", default=OUT_CSV)
    ap.add_argument("--out-md", default=OUT_MD)
    args = ap.parse_args(argv)
    d = pd.read_csv(args.raw)
    c = d[d["protocol"] == "coupled"].copy()

    rows = []
    for metric_label, col in METRICS:
        g = c.groupby(["test_vehicle", "test_family"])[col].mean().reset_index()
        pv = g.pivot(index="test_vehicle", columns="test_family", values=col)
        pv = pv.reindex(index=VEHICLES, columns=FAMILIES)
        if pv.isna().any().any():
            raise SystemExit(f"missing cells for {col}")
        for label, a, b in CONTRASTS:
            va = c[c["method"] == a].groupby(
                ["test_vehicle", "test_family"])[col].mean().reindex(
                    pd.MultiIndex.from_product([VEHICLES, FAMILIES]))
            vb = c[c["method"] == b].groupby(
                ["test_vehicle", "test_family"])[col].mean().reindex(
                    pd.MultiIndex.from_product([VEHICLES, FAMILIES]))
            diff = (va - vb).to_numpy()
            veh_idx = np.repeat(np.arange(len(VEHICLES)), len(FAMILIES))
            fam_idx = np.tile(np.arange(len(FAMILIES)), len(VEHICLES))
            t_lo, t_hi = task_bootstrap(diff)
            v_lo, v_hi = vehicle_bootstrap_exact(diff, veh_idx)
            f_lo, f_hi = family_bootstrap(diff, fam_idx)
            w_lo, w_hi = twoway_bootstrap(diff, veh_idx, fam_idx)
            crv = cr1_ci(diff, veh_idx, len(VEHICLES))
            crf = cr1_ci(diff, fam_idx, len(FAMILIES))
            cgm = cgm_ci(diff, veh_idx, fam_idx)
            rows.append({
                "Metric": metric_label,
                "Contrast": label,
                "Delta": diff.mean(),
                "Task CI": f"[{t_lo:+.4f}, {t_hi:+.4f}]",
                "Vehicle CI": f"[{v_lo:+.4f}, {v_hi:+.4f}]",
                "Family CI": f"[{f_lo:+.4f}, {f_hi:+.4f}]",
                "Two-way CI": f"[{w_lo:+.4f}, {w_hi:+.4f}]",
                "CR1 vehicle CI": f"[{crv[0]:+.4f}, {crv[1]:+.4f}]",
                "CR1 family CI": f"[{crf[0]:+.4f}, {crf[1]:+.4f}]",
                "CGM two-way CI": f"[{cgm[0]:+.4f}, {cgm[1]:+.4f}]",
                "var_vehicle": variance_decomposition(diff, veh_idx, fam_idx)[0],
                "var_family": variance_decomposition(diff, veh_idx, fam_idx)[1],
                "var_residual": variance_decomposition(diff, veh_idx, fam_idx)[2],
            })

    out = pd.DataFrame(rows)
    out.to_csv(args.out_csv, index=False, float_format="%.4f")

    lines = [
        "**Table. Cluster-robust sensitivity for the six coupled contrasts "
        "(28 tasks; seed-averaged per task; 95% percentile CIs).**",
        "",
        "| Metric | Contrast | $\\Delta$ | Task CI | Vehicle CI | Family CI | Two-way CI |",
        "|---|---|---:|---|---|---|---|",
    ]
    keep = {"clean AUC", "PGD AUC", "ECE"}
    for r in rows:
        if r["Metric"] not in keep:
            continue
        lines.append(
            f"| {r['Metric']} | {r['Contrast']} | {r['Delta']:+.4f} | "
            f"{r['Task CI']} | {r['Vehicle CI']} | {r['Family CI']} | "
            f"{r['Two-way CI']} |"
        )
    lines += [
        "",
        "**Variance decomposition of the task-level differences (additive "
        "two-way: vehicle + family + residual).**",
        "",
        "| Metric | Contrast | Vehicle | Family | Residual |",
        "|---|---|---:|---:|---:|",
    ]
    for r in rows:
        if r["Metric"] not in keep:
            continue
        lines.append(
            f"| {r['Metric']} | {r['Contrast']} | {r['var_vehicle']*100:.0f}% | "
            f"{r['var_family']*100:.0f}% | {r['var_residual']*100:.0f}% |"
        )
    lines += [
        "",
        "> Vehicle-cluster CIs are exact over all $4^4=256$ draws and are "
        "necessarily coarse with four clusters; family-cluster and two-way CIs "
        "use 20,000 Monte Carlo draws (seed 20261214). CR1 and CGM intervals "
        "are given in the CSV. The point estimates are unchanged; the question "
        "is only whether the direction and the minimum-effect claims survive.",
    ]
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
