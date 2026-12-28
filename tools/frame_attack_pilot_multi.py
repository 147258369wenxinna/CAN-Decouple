"""TVT 12/17-19: frame-level pilot across held-out attack families.

Extends the 12/16 single-task pilot (silverado x interval) to four held-out
families -- interval, fuzzy, standstill, dos -- with ERM and ERM+FGSM-AT,
five seeds each.  For every family the coupled source excludes that family,
so the clean model, its source-train normalisation, and its calibration all
change; the frame-level attacks on the benign recording do not.

Two questions:
  Q1  Is the 12/16 conclusion stable across families?
      injection detected, bit flip / replay near chance, AT not better.
  Q2  Does displacement magnitude explain detectability?
      For each config and model we compute the per-window worst-node
      displacement in *model space* (source-train normalised, clipped like the
      model input) and the per-window change in logit.  A Spearman correlation
      near zero means the model does not respond to the windows the attack
      moved, however large the displacement is.

Run from can_pilot/:
    python3 tools/frame_attack_pilot_multi.py --seeds 5 --epochs 30
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import exp_coupling as ec
import frame_attack_gen as fg
import frame_attack_pilot as fp
from features import topk_adjacency
from model import param_count
from train import calibrated_prob, device, predict_logits, set_device

N_IDS = 128
N_NODES = N_IDS + 1
OUT_JSON = os.path.join(ROOT, "docs", "w2", "C16_frame_pilot_multi.json")
OUT_MD = os.path.join(ROOT, "docs", "w2", "C16_frame_pilot_multi.md")

FAMILIES = ["interval", "fuzzy", "standstill", "dos"]


def win_displacement(Xc, Xa, pres):
    """Per-window worst-node L_inf displacement in model space."""
    d = np.abs(Xa - Xc)
    d = np.where(pres[..., None], d, -1.0)
    return d.reshape(len(d), -1).max(1)


def logits(model, X, A):
    dev = device()
    with torch.no_grad():
        return np.asarray(predict_logits(
            model, torch.from_numpy(X).float().to(dev),
            torch.from_numpy(A).float().to(dev)))


def write_markdown(out):
    families = out["families"]
    seeds = out["seeds"]
    agg, gate, pf = out["agg"], out["gate"], out["per_family"]

    def setting(key):
        for k, kind, cfgk in fg.CONFIGS:
            if k != key:
                continue
            if kind == "injection":
                return "injection r=%.0f%%" % (100 * cfgk["r"])
            if kind == "bitflip":
                return "bit flip k=%d, q=%.0f%%" % (cfgk["k"], 100 * cfgk["q"])
            return "replay q=%.0f%%" % (100 * cfgk["q"])
        return key

    inj = [k for k, _, _ in fg.CONFIGS if k.startswith("inj")]
    bf = [k for k, _, _ in fg.CONFIGS if k.startswith("bf")]
    rep = [k for k, _, _ in fg.CONFIGS if k.startswith("rep")]
    keys = inj + bf + rep

    inj_min = min(agg["erm"][k]["auc_by_family"][f]
                  for k in inj for f in families)
    bf_max = max(agg["erm"][k]["auc_by_family"][f]
                 for k in bf for f in families)
    rep_min = min(agg["erm"][k]["auc_by_family"][f]
                  for k in rep for f in families)
    rep_max = max(agg["erm"][k]["auc_by_family"][f]
                  for k in rep for f in families)
    d_auc = {k: agg["erm_at"][k]["auc_mean"] - agg["erm"][k]["auc_mean"]
             for k in keys}
    d_best = max(d_auc.values())
    d_worst = min(d_auc.values())
    n_at_better = int(sum(
        1 for k in keys for f in families
        if agg["erm_at"][k]["auc_by_family"][f]
        > agg["erm"][k]["auc_by_family"][f]))

    L = [
        "**Table 1. Clean target AUC by held-out family "
        "(silverado, %d seeds per method).**" % len(seeds),
        "",
        "| Family | ERM clean AUC | ERM+AT clean AUC | ERM FGSM-0.10 AUC "
        "| ERM+AT FGSM-0.10 AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for fam in families:
        L.append("| %s | %.4f | %.4f | %.4f | %.4f |" % (
            fam,
            pf[fam]["clean_by_method"]["erm"],
            pf[fam]["clean_by_method"]["erm_at"],
            pf[fam]["fgsm_by_method"]["erm"],
            pf[fam]["fgsm_by_method"]["erm_at"]))

    L += [
        "",
        "**Table 2. Frame-level detection AUC by family "
        "(mean over seeds; attacked windows are positives).**",
        "",
        "| Attack | " + " | ".join(families) + " | mean ERM | mean AT "
        "| mean dAUC |",
        "|---|" + "---:|" * len(families) + "---:|---:|---:|",
    ]
    for key in keys:
        e = agg["erm"][key]
        a = agg["erm_at"][key]
        L.append("| %s | %s | %.3f | %.3f | %+.3f |" % (
            setting(key),
            " | ".join("%.3f" % e["auc_by_family"][f] for f in families),
            e["auc_mean"], a["auc_mean"], a["auc_mean"] - e["auc_mean"]))

    L += [
        "",
        "**Table 3. Displacement vs model response (ERM, mean over "
        "families/seeds).**",
        "",
        "| Attack | Median worst-node displacement (sd) | Median dlogit "
        "| Spearman(displacement, dlogit) | Mean AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in keys:
        e = agg["erm"][key]
        L.append("| %s | %.2f | %+.2f | %+.2f | %.3f |" % (
            setting(key), e["disp_med"], e["med_dlogit"], e["rho_mean"],
            e["auc_mean"]))

    L += [
        "",
        "Displacement is the per-window maximum of $|X_{att}-X_{clean}|$ over "
        "present nodes, in source-train normalised and clipped model space. "
        "Feature 13 (inter-arrival CV) saturates at the $\\pm10$ clip for "
        "injection and replay, so displacement is not a physical magnitude "
        "comparable across attack types. The Spearman column is a rank "
        "alignment check only: bit flips show $\\rho=0.31$-$0.56$ while their "
        "median logit change is at most 0.2, so co-location of tiny changes "
        "can produce a high rank correlation without detectability; median "
        "$\\Delta$logit is the faithful response measure.",
        "",
        "Gate 1 evidence: injection AUC > 0.8 in all families = %s "
        "(min %.3f); bit flip AUC < 0.65 in all families = %s (max %.3f); "
        "replay spans %.3f-%.3f across families. AT is better in %d/%d "
        "family-config cells; its best mean $\\Delta$AUC is %+.3f and its "
        "worst is %+.3f."
        % (gate["injection_all_families_gt_0_8"], inj_min,
           bf_max < 0.65, bf_max, rep_min, rep_max,
           n_at_better, len(keys) * len(families), d_best, d_worst),
        "",
        "Reading. The feature-space vs frame-level gap is clear and has three "
        "parts. (i) A dense, small perturbation (FGSM, $\\epsilon=0.10$, every "
        "node moved) is still detected on the unseen vehicle at AUC 0.71-0.95 "
        "depending on family, and AT improves it only for fuzzy and "
        "standstill (Table 1); on interval and dos it does not help, and it "
        "lowers clean AUC in all four families. (ii) Sparse frame-level "
        "corruption splits by attack semantics, not by magnitude. Injection "
        "is detected in every family (AUC %.3f-%.3f). Bit flipping is "
        "invisible everywhere (%.3f-%.3f) although the targeted node moves by "
        "up to 3.9 sd. Replay is family-dependent (%.3f-%.3f) at roughly the "
        "same 4-8 sd displacement as injection. (iii) Detection tracks the "
        "source model's response, not displacement: injection shifts the "
        "median logit by 33-54, replay by 3-14, and bit flipping by at most "
        "0.2. For replay the family ordering follows the clean-model AUC "
        "(interval 0.958 to 0.553, dos 0.987 to 0.747, standstill 0.997 to "
        "0.766, fuzzy 0.9997 to 0.920; four points, descriptive): a sharper "
        "benign model puts the same timing shift further across its "
        "boundary. AT changes mean frame-level AUC by at most %+.3f, "
        "degrades replay at q>=30%% by 0.056-0.062, and is better in only "
        "%d/%d cells. Feature-space adversarial training therefore does not "
        "buy frame-level robustness on unseen vehicles and can cost clean "
        "accuracy. This is the interpretable gap Gate 1 asks for; the formal "
        "go/no-go remains 12/20 after the strong-baseline and PR-AUC checks."
        % (inj_min, max(agg["erm"][k]["auc_by_family"][f]
                        for k in inj for f in families),
           min(agg["erm"][k]["auc_by_family"][f]
               for k in bf for f in families), bf_max,
           rep_min, rep_max, d_best, n_at_better,
           len(keys) * len(families)),
        "",
        "**Artifacts:** `%s` (per-family, per-seed details)."
        % os.path.relpath(OUT_JSON, ROOT),
    ]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicle", default="silverado")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--methods", default="erm,erm_at")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--windows", type=int, default=200)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="",
                    help="override the JSON/MD output path (suffix stripped)")
    ap.add_argument("--reuse", action="store_true",
                    help="rebuild the markdown from the existing JSON only")
    args = ap.parse_args()

    if args.out:
        global OUT_JSON, OUT_MD
        base = args.out[:-5] if args.out.endswith(".json") else args.out
        OUT_JSON, OUT_MD = base + ".json", base + ".md"

    if args.reuse:
        with open(OUT_JSON, encoding="utf-8") as fh:
            write_markdown(json.load(fh))
        return

    dev = set_device(args.device)
    print(f"[device] {dev}")
    cfg = fp.make_cfg(args)
    vdir = fp.VEHICLE_FILE[args.vehicle]
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    t0 = time.time()

    groups = ec.get_groups(cfg["data"], list(ec.MAIN_FAMILIES), cfg)
    tasks = {f: next(t for t in ec.build_tasks("coupled", list(ec.MAIN_FAMILIES))
                     if t["test_vehicle"] == vdir and t["test_family"] == f)
             for f in families}

    vocab = ec.vehicle_vocab(cfg["data"], vdir, cfg)
    Xc_raw, Ac_raw, attacked_raw, win_ts = fp.frame_arrays(
        args.vehicle, vocab, args.windows, seed=20261216)
    print(f"[frame] {len(win_ts)} windows, {len(attacked_raw)} configs")

    per_family = {}
    for fam in families:
        tf = time.time()
        task = tasks[fam]
        src = ec.source_view(groups, task["src"], cfg["train_per_group"],
                             cfg["eval_per_group"], win=cfg["win"])
        tgt = ec.target_view(groups, task["tgt"], cfg["target_per_group"])
        views, mu, sd = ec._prep(src, tgt, cfg)
        n_domains = len({v for v, _ in task["src"]})
        Xc, Ac = fp.prep_arrays(Xc_raw, Ac_raw, mu, sd)
        pres_c = Xc_raw[..., 0] > 0.5

        models = []
        for method in methods:
            for seed in seeds:
                model, train_s = ec.train_task(src, task, method, seed, cfg,
                                               n_domains)
                temperature, thr = ec.calibrate(model, views["src_va"],
                                                cfg["calib"], seed)
                tgt_m = ec.evaluate(model, views["tgt"], temperature, thr, cfg)
                models.append({
                    "method": method, "seed": seed, "model": model,
                    "temperature": temperature, "thr": thr,
                    "train_s": float(train_s), "params": int(param_count(model)),
                    "clean_auc": float(tgt_m["auc"]),
                    "auc_fgsm_010": float(tgt_m["auc_fgsm_010"]),
                })
        print(f"[{fam}] {len(models)} models, clean AUC "
              f"{np.mean([m['clean_auc'] for m in models]):.4f} "
              f"({time.time() - tf:.0f}s)")

        logit_c = {m["method"] + str(m["seed"]): logits(m["model"], Xc, Ac)
                   for m in models}
        fam_cfg = {}
        for key, (Xa_raw, Aa_raw) in attacked_raw.items():
            Xa, Aa = fp.prep_arrays(Xa_raw, Aa_raw, mu, sd)
            pres = pres_c | (Xa_raw[..., 0] > 0.5)
            disp = win_displacement(Xc, Xa, pres)
            fam_cfg[key] = {
                "disp_med": float(np.median(disp)),
                "runs": [],
            }
            for m in models:
                tag = m["method"] + str(m["seed"])
                pc = calibrated_prob(logit_c[tag], m["temperature"])
                la = logits(m["model"], Xa, Aa)
                pa = calibrated_prob(la, m["temperature"])
                dm = fp.detect_metrics(pc, pa, m["thr"])
                dlogit = la - logit_c[tag]
                rho = float(spearmanr(disp, dlogit).statistic)
                dm.update({"method": m["method"], "seed": m["seed"],
                           "med_dlogit": float(np.median(dlogit)),
                           "rho_disp_dlogit": rho})
                fam_cfg[key]["runs"].append(dm)
        per_family[fam] = {
            "task_id": task["task_id"],
            "clean_auc": float(np.mean([m["clean_auc"] for m in models])),
            "clean_by_method": {
                meth: float(np.mean([m["clean_auc"] for m in models
                                     if m["method"] == meth]))
                for meth in methods},
            "fgsm_by_method": {
                meth: float(np.mean([m["auc_fgsm_010"] for m in models
                                     if m["method"] == meth]))
                for meth in methods},
            "configs": fam_cfg,
        }

    # ----------------------------- aggregate ----------------------------- #
    agg = {}
    for method in methods:
        agg[method] = {}
        for key in attacked_raw:
            rows = [r for fam in families
                    for r in per_family[fam]["configs"][key]["runs"]
                    if r["method"] == method]
            agg[method][key] = {
                "auc_mean": float(np.mean([r["auc"] for r in rows])),
                "auc_by_family": {
                    fam: float(np.mean([r["auc"] for r in
                                        per_family[fam]["configs"][key]["runs"]
                                        if r["method"] == method]))
                    for fam in families},
                "tpr01_mean": float(np.mean([r["tpr_at_fpr01"] for r in rows])),
                "disp_med": float(np.mean([per_family[fam]["configs"][key]
                                           ["disp_med"] for fam in families])),
                "med_dlogit": float(np.mean([r["med_dlogit"] for r in rows])),
                "rho_mean": float(np.mean([r["rho_disp_dlogit"]
                                           for r in rows])),
            }

    fam_delta = {}
    for key in attacked_raw:
        fam_delta[key] = {
            fam: (np.mean([r["auc"] for r in
                           per_family[fam]["configs"][key]["runs"]
                           if r["method"] == "erm_at"])
                  - np.mean([r["auc"] for r in
                             per_family[fam]["configs"][key]["runs"]
                             if r["method"] == "erm"]))
            for fam in families}

    gate = {
        "families": families,
        "clean_auc_by_family": {f: per_family[f]["clean_auc"]
                                for f in families},
        "injection_auc_min": float(min(
            agg["erm"][k]["auc_mean"] for k in attacked_raw
            if k.startswith("inj"))),
        "injection_all_families_gt_0_8": bool(all(
            v > 0.8 for k in attacked_raw if k.startswith("inj")
            for v in agg["erm"][k]["auc_by_family"].values())),
        "sparse_attacks_auc_max": float(max(
            agg["erm"][k]["auc_mean"] for k in attacked_raw
            if not k.startswith("inj"))),
        "sparse_all_families_lt_0_65": bool(all(
            v < 0.65 for k in attacked_raw if not k.startswith("inj")
            for v in agg["erm"][k]["auc_by_family"].values())),
        "at_mean_delta_max": float(max(
            agg["erm_at"][k]["auc_mean"] - agg["erm"][k]["auc_mean"]
            for k in attacked_raw)),
        "at_better_family_configs": int(sum(
            1 for k in attacked_raw for fam in families
            if fam_delta[k][fam] > 0)),
        "n_family_configs": int(len(attacked_raw) * len(families)),
    }

    out = {
        "vehicle": vdir, "families": families, "methods": methods,
        "seeds": seeds, "windows": int(len(win_ts)),
        "gate": gate, "agg": agg, "fam_delta": fam_delta,
        "per_family": {
            f: {"task_id": per_family[f]["task_id"],
                "clean_auc": per_family[f]["clean_auc"],
                "clean_by_method": per_family[f]["clean_by_method"],
                "fgsm_by_method": per_family[f]["fgsm_by_method"],
                "configs": {
                    k: {"disp_med": v["disp_med"],
                        "runs": v["runs"]}
                    for k, v in per_family[f]["configs"].items()}}
            for f in families},
        "elapsed_s": float(time.time() - t0),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    # ----------------------------- markdown ------------------------------ #
    write_markdown(out)
    print("\njson:", OUT_JSON)


if __name__ == "__main__":
    main()
