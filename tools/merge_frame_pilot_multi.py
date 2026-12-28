"""Merge the per-vehicle frame-level pilots into one 4-vehicle report.

Each input JSON is produced by `frame_attack_pilot_multi.py --vehicle X`.
The merge keeps the same attack keys and reports, for every attack
configuration, the mean over vehicles together with the vehicle range, so
the external-validity claim is no longer a single-vehicle statement.

Run from can_pilot/:
    python3 tools/merge_frame_pilot_multi.py
"""

import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATTERN = os.path.join(ROOT, "docs", "w2", "C16_frame_pilot_multi_*.json")
OUT_JSON = os.path.join(ROOT, "docs", "w2", "C16_frame_pilot_4veh.json")
OUT_MD = os.path.join(ROOT, "docs", "w2", "C16_frame_pilot_4veh.md")
SHORT = {"2011-chevrolet-impala": "impala",
         "2011-chevrolet-traverse": "traverse",
         "2016-chevrolet-silverado": "silverado",
         "2017-subaru-forester": "forester"}


def setting(key):
    # Rebuild the human label from the key alone.
    if key.startswith("inj"):
        return "injection r=%s%%" % key[3:]
    if key.startswith("bf"):
        k = key[2]
        q = key[4:]
        return "bit flip k=%s, q=%s%%" % (k, q)
    if key.startswith("rep"):
        return "replay q=%s%%" % key[3:]
    return key


def main():
    files = sorted(glob.glob(PATTERN))
    if not files:
        raise SystemExit("no per-vehicle JSONs")
    runs = [json.load(open(f, encoding="utf-8")) for f in files]
    vehs = [SHORT[r["vehicle"]] for r in runs]
    fams = runs[0]["families"]
    methods = runs[0]["methods"]
    keys = list(runs[0]["agg"][methods[0]].keys())
    print("[merge]", vehs, len(keys), "configs")

    def per_vehicle(method, key, field):
        return {SHORT[r["vehicle"]]: r["agg"][method][key][field] for r in runs}

    def per_vehicle_family(method, key, fam):
        return {SHORT[r["vehicle"]]: r["agg"][method][key]["auc_by_family"][fam]
                for r in runs}

    clean = {}
    for fam in fams:
        clean[fam] = {}
        for meth in methods:
            clean[fam][meth] = {
                SHORT[r["vehicle"]]: r["per_family"][fam]["clean_by_method"][meth]
                for r in runs}

    merged = {"vehicles": vehs, "families": fams, "methods": methods,
              "seeds": runs[0]["seeds"], "clean": clean, "configs": {}}
    for key in keys:
        rec = {}
        for meth in methods:
            aucs = per_vehicle(meth, key, "auc_mean")
            disps = per_vehicle(meth, key, "disp_med")
            dlogs = per_vehicle(meth, key, "med_dlogit")
            rhos = per_vehicle(meth, key, "rho_mean")
            cells = {(SHORT[r["vehicle"]], fam):
                     r["agg"][meth][key]["auc_by_family"][fam]
                     for r in runs for fam in fams}
            cmin = min(cells, key=cells.get)
            cmax = max(cells, key=cells.get)
            rec[meth] = {
                "auc_mean": float(np.mean(list(cells.values()))),
                "auc_min": float(np.min(list(aucs.values()))),
                "auc_max": float(np.max(list(aucs.values()))),
                "cell_min": float(cells[cmin]),
                "cell_min_label": "%s/%s" % cmin,
                "cell_max": float(cells[cmax]),
                "cell_max_label": "%s/%s" % cmax,
                "auc_by_vehicle": aucs,
                "auc_by_vehicle_family": {"%s/%s" % (v, f): cells[(v, f)]
                                          for v in vehs for f in fams},
                "auc_by_family": {fam: float(np.mean(
                    list(per_vehicle_family(meth, key, fam).values())))
                    for fam in fams},
                "disp_med": float(np.mean(list(disps.values()))),
                "disp_by_vehicle": disps,
                "med_dlogit": float(np.mean(list(dlogs.values()))),
                "dlogit_by_vehicle": dlogs,
                "rho_mean": float(np.mean(list(rhos.values()))),
            }
        rec["delta"] = {
            "mean": float(rec["erm_at"]["auc_mean"] - rec["erm"]["auc_mean"]),
            "by_vehicle": {v: rec["erm_at"]["auc_by_vehicle"][v]
                           - rec["erm"]["auc_by_vehicle"][v] for v in vehs},
            "by_family": {f: rec["erm_at"]["auc_by_family"][f]
                          - rec["erm"]["auc_by_family"][f] for f in fams},
        }
        merged["configs"][key] = rec

    # AT-better vehicle-family cells and per-cell effect range from fam_delta.
    cells = []
    for r in runs:
        for key in keys:
            for fam in fams:
                cells.append((r["fam_delta"][key][fam], SHORT[r["vehicle"]],
                              fam, key))
    vals = np.array([c[0] for c in cells])
    merged["at_better_cells"] = int((vals > 0).sum())
    merged["n_cells"] = int(len(cells))
    cmin = min(cells)
    cmax = max(cells)
    merged["at_delta_cell_min"] = float(cmin[0])
    merged["at_delta_cell_min_at"] = "%s/%s, %s" % (cmin[1], cmin[2],
                                                    setting(cmin[3]))
    merged["at_delta_cell_max"] = float(cmax[0])
    merged["at_delta_cell_max_at"] = "%s/%s, %s" % (cmax[1], cmax[2],
                                                    setting(cmax[3]))

    inj = [k for k in keys if k.startswith("inj")]
    bf = [k for k in keys if k.startswith("bf")]
    rep = [k for k in keys if k.startswith("rep")]
    def cell_extreme(group, fn):
        field = "cell_min" if fn is min else "cell_max"
        val, k = fn((merged["configs"][k]["erm"][field], k) for k in group)
        lbl = merged["configs"][k]["erm"][
            "cell_min_label" if fn is min else "cell_max_label"]
        return val, "%s, %s" % (lbl, setting(k))

    inj_min = cell_extreme(inj, min)
    bf_max = cell_extreme(bf, max)
    rep_min = cell_extreme(rep, min)
    rep_max = cell_extreme(rep, max)
    merged["gate"] = {
        "injection_auc_min": inj_min[0],
        "injection_auc_min_at": inj_min[1],
        "bitflip_auc_max": bf_max[0],
        "bitflip_auc_max_at": bf_max[1],
        "replay_auc_min": rep_min[0],
        "replay_auc_min_at": rep_min[1],
        "replay_auc_max": rep_max[0],
        "replay_auc_max_at": rep_max[1],
        "injection_cells_above_0_8": int(sum(
            1 for k in inj
            for x in merged["configs"][k]["erm"]["auc_by_vehicle_family"].values()
            if x > 0.8)),
        "n_injection_cells": int(len(inj) * len(vehs) * len(fams)),
        "at_better_cells": merged["at_better_cells"],
        "n_cells": merged["n_cells"],
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(merged, fh, indent=2)

    L = [
        "**Table 1. Clean target AUC by held-out family and test vehicle "
        "(ERM / ERM+FGSM-AT, %d seeds per vehicle; each vehicle is unseen "
        "during training).**" % len(merged["seeds"]),
        "",
        "| Family | " + " | ".join(vehs) + " | ERM mean | AT mean |",
        "|---|" + "---:|" * len(vehs) + "---:|---:|",
    ]
    for fam in fams:
        vals = [clean[fam]["erm"][v] for v in vehs]
        ats = [clean[fam]["erm_at"][v] for v in vehs]
        L.append("| %s | %s | %.4f | %.4f |" % (
            fam, " | ".join("%.4f" % x for x in vals),
            np.mean(vals), np.mean(ats)))

    L += [
        "",
        "**Table 2. Frame-level detection AUC by attack (ERM; family column "
        "is the mean over vehicles and seeds; brackets give the worst and "
        "best vehicle-family cell).**",
        "",
        "| Attack | " + " | ".join(fams) + " | mean [cell min, cell max] |",
        "|---|" + "---:|" * len(fams) + "---:|",
    ]
    for key in keys:
        c = merged["configs"][key]["erm"]
        L.append("| %s | %s | %.3f [%.3f, %.3f] |" % (
            setting(key),
            " | ".join("%.3f" % c["auc_by_family"][f] for f in fams),
            c["auc_mean"], c["cell_min"], c["cell_max"]))

    L += [
        "",
        "**Table 3. AT effect on frame-level AUC (ERM+FGSM-AT minus ERM; "
        "mean over vehicles, families and seeds).**",
        "",
        "| Attack | Mean dAUC | Worst vehicle | Worst family |",
        "|---|---:|---|---|",
    ]
    for key in keys:
        d = merged["configs"][key]["delta"]
        wv = min(d["by_vehicle"], key=d["by_vehicle"].get)
        wf = min(d["by_family"], key=d["by_family"].get)
        L.append("| %s | %+.3f | %s (%+.3f) | %s (%+.3f) |" % (
            setting(key), d["mean"], wv, d["by_vehicle"][wv],
            wf, d["by_family"][wf]))

    L += [
        "",
        "**Table 4. Displacement vs model response (ERM, mean over vehicles, "
        "families and seeds).**",
        "",
        "| Attack | Displacement (sd) | Median dlogit | Spearman rho |",
        "|---|---:|---:|---:|",
    ]
    for key in keys:
        c = merged["configs"][key]["erm"]
        L.append("| %s | %.2f | %+.2f | %+.2f |" % (
            setting(key), c["disp_med"], c["med_dlogit"], c["rho_mean"]))

    g = merged["gate"]
    L += [
        "",
        "Gate 1 evidence across four unseen vehicles: injection AUC > 0.8 in "
        "%d/%d vehicle-family-configuration cells (%s; minimum %.3f at %s); "
        "bit-flip AUC < 0.65 in every cell = %s (max %.3f at %s); replay "
        "spans %.3f-%.3f (%s to %s). AT is better in %d/%d "
        "vehicle-family-configuration cells (%.0f%%)."
        % (g["injection_cells_above_0_8"], g["n_injection_cells"],
           "all" if g["injection_cells_above_0_8"] == g["n_injection_cells"]
           else "not all", g["injection_auc_min"], g["injection_auc_min_at"],
           g["bitflip_auc_max"] < 0.65, g["bitflip_auc_max"],
           g["bitflip_auc_max_at"], g["replay_auc_min"], g["replay_auc_max"],
           g["replay_auc_min_at"], g["replay_auc_max_at"],
           g["at_better_cells"], g["n_cells"],
           100.0 * g["at_better_cells"] / g["n_cells"]),
        "",
        "Reading. The three-way split is a four-vehicle result, not a "
        "silverado anecdote, with one boundary: injection is detected in "
        "%d of %d vehicle-family-configuration cells (AUC >= 0.80), and the "
        "exceptions are forester/interval at r <= 50%% (%.3f, %.3f, %.3f). "
        "Bit flipping is invisible everywhere (maximum cell AUC %.3f). "
        "Replay is the only family-dependent attack, spanning %.3f-%.3f "
        "across cells; averaged over its three intensities, its family means "
        "order interval %.3f < dos %.3f < standstill %.3f < fuzzy %.3f, but "
        "that ordering is not monotone in the family-mean clean AUC once "
        "four vehicles are averaged. The mechanism is unchanged: injection "
        "and replay displace the worst node by a similar amount, but only "
        "injection moves the logit by tens; bit flips move neither. AT's "
        "mean effect on frame-level AUC ranges from %+.3f to %+.3f by "
        "configuration (overall %+.4f) and is better in %d/%d cells (%.0f%%), "
        "but per-cell effects are heterogeneous (%+.3f to %+.3f), and its "
        "clean cost is concentrated in silverado (%+.4f mean). The full "
        "per-vehicle, per-seed tables are in the JSON."
        % (g["injection_cells_above_0_8"], g["n_injection_cells"],
           merged["configs"]["inj10"]["erm"]["auc_by_vehicle_family"][
               "forester/interval"],
           merged["configs"]["inj30"]["erm"]["auc_by_vehicle_family"][
               "forester/interval"],
           merged["configs"]["inj50"]["erm"]["auc_by_vehicle_family"][
               "forester/interval"],
           g["bitflip_auc_max"], g["replay_auc_min"], g["replay_auc_max"],
           np.mean([merged["configs"][k]["erm"]["auc_by_family"]["interval"]
                    for k in rep]),
           np.mean([merged["configs"][k]["erm"]["auc_by_family"]["dos"]
                    for k in rep]),
           np.mean([merged["configs"][k]["erm"]["auc_by_family"]["standstill"]
                    for k in rep]),
           np.mean([merged["configs"][k]["erm"]["auc_by_family"]["fuzzy"]
                    for k in rep]),
           min(merged["configs"][k]["delta"]["mean"] for k in keys),
           max(merged["configs"][k]["delta"]["mean"] for k in keys),
           float(np.mean([merged["configs"][k]["delta"]["mean"]
                          for k in keys])),
           g["at_better_cells"], g["n_cells"],
           100.0 * g["at_better_cells"] / g["n_cells"],
           merged["at_delta_cell_min"], merged["at_delta_cell_max"],
           np.mean([merged["configs"][k]["delta"]["by_vehicle"]["silverado"]
                    for k in keys])),
        "",
        "**Artifacts:** `%s`." % os.path.relpath(OUT_JSON, ROOT),
    ]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("\njson:", OUT_JSON)


if __name__ == "__main__":
    main()
