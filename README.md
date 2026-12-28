# Generalization–Robustness–Calibration Decoupling in Cross-Vehicle CAN Intrusion Detection

Companion code and aggregate results for the manuscript submitted to
*IEEE Transactions on Vehicular Technology* (2027).

**Authors:** Wenxin Na (corresponding, ORCID 0009-0001-4121-1299) and Yingwei Yang.

The study measures clean accuracy, adversarial robustness, and calibration of
cross-vehicle CAN intrusion detectors on a single 2×2 factorial grid
(ERM/DANN × no-AT/FGSM-AT), plus a federated 2×2 and four leave-one-vehicle-out
folds. This repository contains everything needed to regenerate the paper's
statistical claims from the included per-run result tables, and the code needed
to rerun the experiments from the public dataset.

## What is included

- Training, attack, aggregation, and statistics code (Python 3.13, CPU-only)
- Reference configurations for the centralized, federated, and attack grids
- Per-run aggregate results (CSV) behind Tables II–V, Figures 1–5, and
  supplement Tables S19, S22–S25
- Analysis scripts that reproduce the paper's statistics from those CSVs
- Unit tests for the data pipeline and metrics

**Not included:** raw CAN recordings (12.7 GB — see *Dataset* below) and model
checkpoints. The detector has 6,658–7,237 parameters and one run trains from
scratch in about 20 s on 8 CPU threads, so reruns are cheap.

## Dataset

The experiments use the public **can-train-and-test (CT&T)** dataset, pinned to
commit `c7e146cc75a5bac5d79e2a064e300e2276d24c51`:

<https://bitbucket.org/brooke-lampe/can-dataset>

Four vehicles: 2011 Chevrolet Impala, 2011 Chevrolet Traverse, 2016 Chevrolet
Silverado, 2017 Subaru Forester. Download the CSV files (about 12.7 GB) with:

```bash
python3 scripts/download_ctt.py --out data/raw/ctt
```

The dataset is distributed under its own license; consult the upstream
repository before redistributing.

## Environment

Python 3.13.x, CPU only, 8 threads.

```bash
python3 -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r requirements.txt
python3 scripts/check_env.py
```

## Quick start

```bash
# one fast smoke cell (1 seed, 8 epochs, 300 windows/group)
python3 exp_coupling.py --quick --out results_smoke

# full centralized grid (28 tasks x 4 methods x 5 seeds)
python3 exp_coupling.py --protocol coupled --seeds 5 --out results_repro
python3 exp_coupling.py --protocol lovo    --seeds 5 --out results_repro
python3 exp_coupling.py --protocol loafo   --seeds 1 --out results_repro

# federated grid (4 folds x 4 methods x 5 seeds)
python3 exp_fed.py --seeds 5 --out results_repro
```

The three centralized protocols append to the same `raw.csv`, keyed by
`(protocol, task_id, method, seed)`, so an interrupted grid resumes.

## Reproducing the paper from the included results

No dataset is needed for this part. From the repository root:

```bash
# aggregate per-run rows into per-task tables
python3 aggregate.py --raw results/main/raw_coupled_lovo_loafo.csv --out tables

# Tables II-V: cell means, LOVO, federated descriptives
python3 stats_ext.py --raw results/main/raw_coupled_lovo_loafo.csv \
                     --raw-fed results/main/raw_fed.csv --out tables

# Table III: TOST equivalence, method x condition interaction, 2x2 factorial
python3 analysis/table3_stats.py --raw results/main/raw_coupled_lovo_loafo.csv

# Table S19: vehicle / family / two-way cluster bootstrap
python3 tools/cluster_sensitivity.py

# Figures 1-4
python3 make_figs.py --tables tables --out figures --fmt pdf

# Figure 5 (frame-level pilot)
python3 tools/plot_frame_pilot_4veh.py

# 53 automated consistency checks over the aggregated tables
python3 verify_c4.py --raw results/main/raw_coupled_lovo_loafo.csv \
                     --tables tables --skip-reference
python3 verify_c5_lovo.py    # 51 additional LOVO checks
```

`analysis/table3_stats.py` should print, among other rows:

```
ERM+AT-ERM          +0.0214    [+0.0120, +0.0318]    0.0002
DANN+AT-DANN        +0.0136    [+0.0046, +0.0232]    0.0018
...
-- PGD AUC --
  AT main     +0.0163    [+0.0083, +0.0250]  p=0.0002038
  DANN main   +0.0049    [-0.0005, +0.0108]  p=0.1618
  AT x DANN   -0.0083    [-0.0202, +0.0008]  p=0.3944
```

All six clean-AUC contrasts pass TOST at δ = 0.005 (largest 90% CI bound
0.0033, largest p = 0.0027). Bootstrap intervals can differ from the manuscript
in the third decimal because of Monte Carlo seed.

## Runtime

| Grid | Runs | Mean time/run | Total (8 CPU threads) |
|---|---:|---:|---:|
| coupled + LOVO + LOAFO | 752 | 20.5 s | ≈ 4.3 h |
| federated | 80 | 52.7 s | ≈ 1.2 h |

## Repository layout

```
.
├── analysis/table3_stats.py   TOST, interaction, 2x2 factorial (Table III)
├── configs/                   reference configurations (CLI flags)
├── docs/                      reproduction guide and results map
├── scripts/                   dataset download and environment check
├── tools/                     cluster sensitivity, attack-budget and
│                              recording-disjoint reruns, figure scripts
├── tests/                     unit tests for loader, features, metrics
├── results/
│   ├── main/                  per-run CSVs: coupled+LOVO+LOAFO, federated,
│   │                          ablations
│   ├── revision/              attack-budget, recording-disjoint, threshold,
│   │                          cluster and deployment results
│   ├── frame_pilot/           frame-level pilot aggregate (Figure 5)
│   └── summary/               revision-time summary logs
├── figures/                   regenerated figures
├── exp_coupling.py            centralized 2x2 grid (coupled/LOVO/LOAFO)
├── exp_fed.py                 federated 2x2 grid
├── aggregate.py               per-task aggregation
├── stats_ext.py               contrasts, CIs, federated descriptives
├── verify_c4.py               consistency checks over aggregated tables
└── ...
```

See `docs/RESULTS_MAP.md` for the artifact-to-file mapping and
`docs/REPRODUCE.md` for a step-by-step rerun guide.

## License and citation

Code is released under the MIT License (see `LICENSE`). The aggregate result
CSVs are released under CC BY 4.0. If you use this repository, please cite the
article (see `CITATION.cff`).

## Contact

Wenxin Na — nwx258@outlook.com
