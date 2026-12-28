"""Generate the S3 (frame-level pilot) markdown block for the supplement.

Reads docs/w2/C16_frame_pilot_4veh.json (written by merge_frame_pilot_multi.py)
and writes docs/w2/C16_supplement_S3.md. The block is spliced into
C16_supplement.md before the "## S4." heading by splice_supp_s3.py.

Run from can_pilot/:
    python3 tools/make_supp_frame_tables.py
"""

import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "docs", "w2", "C16_frame_pilot_4veh.json")
OUT = os.path.join(ROOT, "docs", "w2", "C16_supplement_S3.md")

ORDER = ["inj10", "inj30", "inj50",
         "bf1q10", "bf1q30", "bf2q10", "bf2q30", "bf4q10", "bf4q30",
         "rep10", "rep30", "rep50"]


def setting(key):
    if key.startswith("inj"):
        return "injection r=%s%%" % key[3:]
    if key.startswith("bf"):
        return "bit flip k=%s, q=%s%%" % (key[2], key[4:])
    return "replay q=%s%%" % key[3:]


def main():
    d = json.load(open(SRC, encoding="utf-8"))
    vehs = d["vehicles"]
    fams = d["families"]
    keys = [k for k in ORDER if k in d["configs"]]

    L = []
    L.append("## S3. Frame-Level External-Validity Pilot")
    L.append("")
    L.append(
        "The pilot asks whether the feature-space robustness conclusions survive "
        "when the perturbation is applied to CAN frames rather than to node "
        "features. For each unseen test vehicle and each of four held-out attack "
        "families (interval, fuzzy, standstill, dos), we retrain the coupled "
        "source model, rebuild 200 benign windows from the attack-free recording, "
        "and apply three frame-level manipulations to the dominant ID of each "
        "window: injection of $r\\in\\{10,30,50\\}$% of the window frames, bit "
        "flips of $k\\in\\{1,2,4\\}$ bits on $q\\in\\{10,30\\}$% of the "
        "dominant-ID frames, and replay of $q\\in\\{10,30,50\\}$% of those "
        "frames with a 0.2--2 ms shift. Detection AUC treats attacked windows as "
        "positives; every configuration is averaged over five seeds. The pilot is "
        "an external-validity check with synthetic manipulations, not a physical "
        "testbed or a second benchmark.")

    L.append("")
    L.append("**Table S8. Clean target AUC by held-out family and test vehicle "
             "(ERM / ERM+FGSM-AT, five seeds per vehicle).**")
    L.append("")
    L.append("| Vehicle | Family | ERM | ERM+AT |")
    L.append("|---|---|---:|---:|")
    for v in vehs:
        for f in fams:
            e = d["clean"][f]["erm"][v]
            a = d["clean"][f]["erm_at"][v]
            L.append("| %s | %s | %.4f | %.4f |" % (v, f, e, a))

    L.append("")
    L.append("**Table S9. Frame-level detection AUC by attack configuration "
             "(ERM; family column is the mean over vehicles and seeds; the "
             "bracket gives the worst and best vehicle--family cell).**")
    L.append("")
    L.append("| Attack | " + " | ".join(fams)
             + " | Mean [cell min, cell max] |")
    L.append("|---|" + "---:|" * len(fams) + "---:|")
    for k in keys:
        c = d["configs"][k]["erm"]
        L.append("| %s | %s | %.3f [%.3f, %.3f] |" % (
            setting(k),
            " | ".join("%.3f" % c["auc_by_family"][f] for f in fams),
            c["auc_mean"], c["cell_min"], c["cell_max"]))

    L.append("")
    L.append("**Table S10. AT effect on frame-level AUC (ERM+FGSM-AT minus "
             "ERM; mean over vehicles, families and seeds).**")
    L.append("")
    L.append("| Attack | Mean $\\Delta$AUC | Worst veh. | Worst fam. |")
    L.append("|---|---:|---|---|")
    for k in keys:
        dl = d["configs"][k]["delta"]
        wv = min(dl["by_vehicle"], key=dl["by_vehicle"].get)
        wf = min(dl["by_family"], key=dl["by_family"].get)
        L.append("| %s | %+.3f | %s %+.3f | %s %+.3f |" % (
            setting(k), dl["mean"], wv, dl["by_vehicle"][wv],
            wf, dl["by_family"][wf]))

    L.append("")
    L.append("**Table S11. Displacement versus model response (ERM; mean over "
             "vehicles, families and seeds).**")
    L.append("")
    L.append("| Attack | Disp. (sd) | $\\Delta$logit | Spearman $\\rho$ |")
    L.append("|---|---:|---:|---:|")
    for k in keys:
        c = d["configs"][k]["erm"]
        L.append("| %s | %.2f | %+.2f | %+.2f |" % (
            setting(k), c["disp_med"], c["med_dlogit"], c["rho_mean"]))

    L.append("")
    L.append("**Table S12. Gate evidence by test vehicle (ERM, five seeds).**")
    L.append("")
    L.append("| Vehicle | Injection min AUC | Bit-flip max AUC | Replay "
             "AUC range | Clean AUC ERM / AT |")
    L.append("|---|---:|---:|---|---:|")
    for v in vehs:
        def cell(k, f):
            return d["configs"][k]["erm"]["auc_by_vehicle_family"][
                "%s/%s" % (v, f)]
        inj = min(cell(k, f) for k in keys if k.startswith("inj")
                  for f in fams)
        bf = max(cell(k, f) for k in keys if k.startswith("bf")
                 for f in fams)
        reps = [cell(k, f) for k in keys if k.startswith("rep")
                for f in fams]
        ce = np.mean([d["clean"][f]["erm"][v] for f in fams])
        ca = np.mean([d["clean"][f]["erm_at"][v] for f in fams])
        L.append("| %s | %.3f | %.3f | %.3f--%.3f | %.4f / %.4f |" % (
            v, inj, bf, min(reps), max(reps), ce, ca))

    rep_keys = [k for k in keys if k.startswith("rep")]
    fam_means = {f: float(np.mean([d["configs"][k]["erm"]["auc_by_family"][f]
                                   for k in rep_keys])) for f in fams}
    cfg_deltas = [d["configs"][k]["delta"]["mean"] for k in keys]
    L.append("")
    L.append(
        "> Reading. Injection is detected in 45 of 48 vehicle--family--"
        "configuration cells (AUC $\\geq$ 0.80); the three exceptions are all "
        "forester/interval at $r\\leq50\\%%$ (0.648, 0.713, 0.760). Bit "
        "flipping is invisible everywhere (maximum cell AUC 0.583) even "
        "though the targeted node moves by up to 2.7 standard deviations, "
        "and replay is the only family-dependent attack, spanning "
        "0.526--0.920 across cells. Averaged over its three intensities the "
        "replay family means order interval %.3f < dos %.3f < standstill "
        "%.3f < fuzzy %.3f, but that order is not monotone in the "
        "family-mean clean AUC once four vehicles are averaged. AT changes "
        "frame-level AUC by %+.3f to %+.3f per configuration (overall "
        "%+.4f) and is better in 86/192 cells (45%%), but per-cell effects "
        "are heterogeneous (%+.3f to %+.3f); its clean cost is concentrated "
        "in silverado (%+.4f mean). Feature 13 saturates at the $\\pm10$ "
        "clip for injection and replay, so displacement is not a physical "
        "magnitude comparable across attack types; detection tracks the "
        "source model's logit response, not the displacement size."
        % (fam_means["interval"], fam_means["dos"], fam_means["standstill"],
           fam_means["fuzzy"], min(cfg_deltas), max(cfg_deltas),
           float(np.mean(cfg_deltas)), d["at_delta_cell_min"],
           d["at_delta_cell_max"],
           float(np.mean([d["configs"][k]["delta"]["by_vehicle"]["silverado"]
                          for k in keys]))))

    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
