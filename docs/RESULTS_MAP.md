# Artifact-to-file map

All paths are relative to the repository root. "Regenerate" means the result is
produced from the included CSV without the raw dataset; "rerun" means the
experiment must be retrained from the dataset.

| Paper artifact | Source file | Script / command | Kind |
|---|---|---|---|
| Table II (2×2 cells) | `results/main/raw_coupled_lovo_loafo.csv` | `aggregate.py --raw ... --out tables` → `tables/coupled_main.csv` | regenerate |
| Table III (six Holm contrasts) | same | `stats_ext.py --raw ... --out tables` → `tables/stats_ext.csv` | regenerate |
| Table III (TOST, interaction, 2×2) | same | `analysis/table3_stats.py --raw ...` | regenerate |
| Table IV (federated) | `results/main/raw_fed.csv` | `stats_ext.py --raw-fed ...` → `tables/fed_desc.csv` | regenerate |
| Table V (LOVO) | `results/main/raw_coupled_lovo_loafo.csv` (`protocol=lovo`) | `aggregate.py` → `tables/lovo_main.csv` | regenerate |
| Figures 1–4 | aggregated tables | `make_figs.py --tables tables --out figures` | regenerate |
| Figure 5 (frame pilot) | `results/frame_pilot/frame_pilot_4veh.json` | `tools/plot_frame_pilot_4veh.py` | regenerate |
| Table S19 (cluster bootstrap) | `results/main/raw_coupled_lovo_loafo.csv` | `tools/cluster_sensitivity.py` | regenerate |
| Table S20 (boundary purge) | — | `exp_coupling.py --boundary-purge` | rerun |
| Table S21 (factorial decomposition) | same as Table III | `analysis/table3_stats.py` section 3 | regenerate |
| Table S22 (threshold rule) | `results/revision/threshold_rule_raw.csv`, `results/revision/deploy_summary.csv`, `results/revision/oracle_scores/*.npz` | `analyze_c13.py results/revision/threshold_rule_raw.csv` | regenerate (summary) |
| Table S23 (attack budget) | `results/revision/attack_budget_raw.csv` | `tools/c28_attack_sensitivity.py` | included; rerun to regenerate |
| Table S24 (recording-disjoint split) | `results/revision/recording_disjoint_raw.csv` | `tools/c28_recording_disjoint.py` | included; rerun to regenerate |
| Table S25 (runtime) | `train_s` column of any raw CSV | — | regenerate |
| Vocabulary ablation | `results/main/raw_ablation_ctrl.csv`, `raw_ablation_n64.csv` | `analyze_c6.py --control results/main/raw_ablation_ctrl.csv --abl results/main/raw_ablation_n64.csv --name n_ids=64` | regenerate |
| Calibration-prior ablation | `results/main/raw_calib_bal.csv`, `raw_calib_bal_c.csv` | `analyze_c6.py` | regenerate |
| Federated rerun check | `results/main/raw_fed_check.csv` | — | included |
| ECE LOVO check | `results/main/raw_ece_lovo.csv` | — | included |

## Expected headline numbers

From `analysis/table3_stats.py` on the included CSV:

- Six clean-AUC contrasts pass TOST at δ = 0.005; largest 90% CI bound 0.0033,
  largest TOST p = 0.0027.
- AT × condition interaction: ERM+AT−ERM +0.0214 (p = 0.0002),
  DANN+AT−DANN +0.0136 (p = 0.0018), DANN+AT−ERM +0.0128 (p = 0.012),
  DANN−ERM +0.0086 (p = 0.073).
- PGD 2×2: AT main +0.0163 (p = 2.0e-4), DANN main +0.0049 (p = 0.16),
  AT×DANN −0.0083 (p = 0.39).
- ECE: AT×DANN +0.0206 (p = 0.0014).

Bootstrap intervals may differ in the third decimal from the manuscript because
of the Monte Carlo seed (default 0 here).
