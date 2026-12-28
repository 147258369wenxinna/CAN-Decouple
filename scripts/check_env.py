#!/usr/bin/env python3
"""Environment self-check. Run from the repository root.

Level 1 (statistics from included results) needs only the Python packages.
Level 2 (full rerun) additionally needs the CT&T CSV recordings under
data/raw/ctt; their absence is reported as a note, not a failure.
"""
import glob
import sys

ok = True


def line(k, v):
    print(f"{k:<30}{v}")


if sys.version_info < (3, 10):
    line("python", f"{sys.version.split()[0]} (need >= 3.10)")
    ok = False
else:
    line("python", sys.version.split()[0])

for mod in ["torch", "numpy", "pandas", "sklearn", "matplotlib", "scipy"]:
    try:
        m = __import__(mod)
        line(mod, getattr(m, "__version__", "unknown"))
    except Exception as e:  # noqa: BLE001
        line(mod, f"MISSING ({e})")
        ok = False

try:
    import torch
    line("cuda", torch.cuda.is_available())
except Exception:  # noqa: BLE001
    pass

csvs = glob.glob("data/raw/ctt/**/*.csv", recursive=True)
line("data CSVs", f"{len(csvs)} (298 expected for a full rerun; optional)")
if 0 < len(csvs) != 298:
    print("  note: partial dataset; some tasks will be skipped")

for f in ["exp_coupling.py", "exp_fed.py", "aggregate.py", "stats_ext.py",
          "analysis/table3_stats.py", "results/main/raw_coupled_lovo_loafo.csv"]:
    exists = __import__("os").path.exists(f)
    line(f, "ok" if exists else "MISSING")
    ok = ok and exists

print("\nRESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
