# Reproduction guide

Two levels of reproduction are supported.

- **Level 1 — statistics from the included results (no dataset, ~5 minutes).**
  Regenerates every table and figure that depends only on per-run metrics.
- **Level 2 — full rerun from raw CAN recordings (~6 CPU-hours plus download).**
  Retrains all 832 centralized and federated runs.

## Level 1: statistics from included results

```bash
python3 -m pip install -r requirements.txt

mkdir -p tables figures

python3 aggregate.py --raw results/main/raw_coupled_lovo_loafo.csv --out tables
python3 stats_ext.py  --raw results/main/raw_coupled_lovo_loafo.csv \
                      --raw-fed results/main/raw_fed.csv --out tables
python3 analysis/table3_stats.py --raw results/main/raw_coupled_lovo_loafo.csv
python3 tools/cluster_sensitivity.py
python3 make_figs.py --tables tables --out figures --fmt pdf
python3 tools/plot_frame_pilot_4veh.py
python3 verify_c4.py --raw results/main/raw_coupled_lovo_loafo.csv \
                     --tables tables --skip-reference
```

Expected: `verify_c4.py` ends with `53 passed, 0 failed, 5 warnings`; the five
warnings are soft plausibility bounds (seed spread, ECE ordering), not errors.

`tools/cluster_sensitivity.py` rewrites
`results/revision/cluster_sensitivity.csv`, which should be byte-identical to
the included copy.

## Level 2: full rerun from the dataset

### 1. Environment

- Python 3.13.x
- CPU with 8 threads (GPU is optional; the paper is CPU-only)
- RAM ≥ 8 GB, disk ≥ 20 GB free (13 GB data + ~4 GB window cache)

```bash
python3 -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r requirements.txt
python3 scripts/check_env.py
```

### 2. Data

```bash
python3 scripts/download_ctt.py --out data/raw/ctt
```

This fetches the CSV recordings of the four vehicles at the pinned commit
(`c7e146cc75a5bac5d79e2a064e300e2276d24c51`), about 298 files / 12.7 GB. Use
`--dry-run` first to see the file count and size.

### 3. Smoke test

```bash
python3 exp_coupling.py --quick --out results_smoke
```

Expected: a few minutes, one seed, eight epochs, `results_smoke/raw.csv`
non-empty.

### 4. Full centralized grid

Run the three protocols into the same output directory; each appends to
`raw.csv` and resumes after interruption.

```bash
python3 exp_coupling.py --protocol coupled --seeds 5 --out results_repro
python3 exp_coupling.py --protocol lovo    --seeds 5 --out results_repro
python3 exp_coupling.py --protocol loafo   --seeds 1 --out results_repro
```

Expected: 560 + 80 + 112 = 752 rows. Mean 20.5 s per run on 8 threads,
about 4.3 h total.

### 5. Federated grid

```bash
python3 exp_fed.py --seeds 5 --out results_repro
```

Expected: 80 rows (4 folds × 4 methods × 5 seeds), mean 52.7 s per run, about
1.2 h.

### 6. Revision experiments (optional)

```bash
# attack-budget sensitivity: PGD 5/10/20 steps, 3 restarts, source sigma, FGSM
python3 tools/c28_attack_sensitivity.py     # writes results/revision/attack_budget/

# recording-disjoint split: whole recordings assigned to train/val/cal/test
python3 tools/c28_recording_disjoint.py     # writes results/revision/recording_disjoint/
```

Each retrains the four methods on 28 tasks for seed 0 (112 runs). The included
`results/revision/*_raw.csv` files are the outputs used in the manuscript.

### 7. Compare with the manuscript

```bash
python3 aggregate.py --raw results_repro/raw.csv --out tables_repro
python3 analysis/table3_stats.py --raw results_repro/raw.csv
```

Small differences are expected from CUDA/CPU nondeterminism; the sign and
significance pattern should match. The manuscript was produced with the
included result CSVs, not with a fresh rerun.

## Troubleshooting

- **Slow first run:** the first pass parses the CSV recordings and builds the
  window cache (`cache_ctt/`). Later runs reuse it.
- **Out of memory:** reduce `--win-per-group` or run one protocol at a time.
- **Different CPU thread count:** set `OMP_NUM_THREADS=8` and
  `torch.set_num_threads(8)` (the scripts read `--device`; thread count follows
  PyTorch defaults).
- **No GPU:** all paper numbers are CPU-only; a GPU changes timing, not the
  protocol.
