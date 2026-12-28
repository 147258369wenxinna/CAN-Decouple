"""Deployment-overhead microbenchmark for the TVT revision.

Measures, on CPU:
  1. per-window preprocessing cost (32-dim node features + top-5 graph) from a
     real CT&T recording;
  2. model size and single/batched inference latency (ERM and DANN);
  3. peak RSS for a batch-64 forward pass;
  4. federated communication volume per round / per run.

Outputs docs/w2/C16_deployment_overhead.md and .json. Run from can_pilot/.
"""

import glob
import json
import os
import sys
import time

import numpy as np
import psutil
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import load_real
from features import apply_id_vocab, build_windows, id_vocab, topk_adjacency
from model import build_model, param_count

OUT_MD = os.path.join(ROOT, "docs", "w2", "C16_deployment_overhead.md")
OUT_JSON = os.path.join(ROOT, "docs", "w2", "C16_deployment_overhead.json")

N_IDS = 128
N_NODES = N_IDS + 1
N_CLIENTS = 4
N_ROUNDS = 15


def _rss_mb():
    return psutil.Process().memory_info().rss / 1024 ** 2


def measure_preprocessing():
    f = sorted(glob.glob(os.path.join(
        ROOT, "data/raw/ctt/2016-chevrolet-silverado/attack-free/attack-free-1.csv")))[0]
    d = load_real.load("ctt", root=os.path.join(ROOT, "data/raw/ctt"), files=[f])
    vocab = id_vocab(d["ids"], n_ids=N_IDS)
    ids = apply_id_vocab(d["ids"], vocab, n_ids=N_IDS)
    n_win = 200
    t0 = time.perf_counter()
    X, A, y, _, _ = build_windows(
        d["ts"], ids, d["payload"], d["labels"],
        win=0.2, stride=0.1, n_ids=N_IDS, max_windows=n_win,
    )
    t_feat = time.perf_counter() - t0
    t0 = time.perf_counter()
    topk_adjacency(A, 5)
    t_graph = time.perf_counter() - t0
    span = float(d["ts"][-1] - d["ts"][0])
    frames_per_win = len(d["ts"]) / (span / 0.2)
    return {
        "windows": int(len(y)),
        "frames_per_window": frames_per_win,
        "feature_ms_per_window": t_feat / len(y) * 1000,
        "graph_ms_per_window": t_graph / len(y) * 1000,
        "total_ms_per_window": (t_feat + t_graph) / len(y) * 1000,
    }


def measure_latency(model, threads, batch):
    torch.set_num_threads(threads)
    X = torch.randn(batch, N_NODES, 32)
    A = torch.rand(batch, N_NODES, N_NODES)
    with torch.no_grad():
        for _ in range(20):
            model(X, A)
        ts = []
        for _ in range(300):
            t = time.perf_counter()
            model(X, A)
            ts.append(time.perf_counter() - t)
    ts = np.asarray(ts) * 1000.0
    return {
        "median_ms": float(np.median(ts)),
        "p95_ms": float(np.percentile(ts, 95)),
        "per_window_ms": float(np.median(ts) / batch),
    }


def measure_rss(n_domains):
    """Peak RSS of a batch-64 forward, measured in a fresh process.

    The baseline process builds the model and allocates the same inputs but
    never runs a forward pass, so the delta isolates inference activations.
    """
    code = r"""
import sys, torch
sys.path.insert(0, %r)
from model import build_model
torch.set_num_threads(1)
m = build_model("gcn", n_domains=%d, n_ids=%d).eval()
X = torch.randn(64, %d, 32)
A = torch.rand(64, %d, %d)
with torch.no_grad():
    if %r:
        for _ in range(10):
            out = m(X, A)
        out[0].sum().item()
print(torch.cuda.is_available())
import re
hwm = [l for l in open("/proc/self/status") if l.startswith("VmHWM")][0]
print(int(re.findall(r"\d+", hwm)[0]) / 1024)
""" % (ROOT, n_domains, N_NODES, N_NODES, N_NODES, N_NODES, True)
    code_base = code.replace("if True:", "if False:")
    import subprocess
    fwd = float(subprocess.check_output(
        [sys.executable, "-c", code], cwd=ROOT).decode().strip().splitlines()[-1])
    base = float(subprocess.check_output(
        [sys.executable, "-c", code_base], cwd=ROOT).decode().strip().splitlines()[-1])
    return {"batch": 64, "peak_rss_mb": fwd, "baseline_rss_mb": base,
            "rss_delta_mb": fwd - base}


def main():
    torch.manual_seed(0)
    prep = measure_preprocessing()

    models = {
        "ERM": build_model("gcn", n_domains=0, n_ids=N_NODES).eval(),
        "DANN": build_model("gcn", n_domains=3, n_ids=N_NODES).eval(),
    }
    results = {}
    for name, m in models.items():
        n_params = param_count(m)
        entry = {
            "params": int(n_params),
            "param_kb_fp32": n_params * 4 / 1024,
            "latency": {},
            "rss": measure_rss(3 if name == "DANN" else 0),
        }
        for th in (1, 4):
            for batch in (1, 64):
                entry["latency"][f"threads{th}_batch{batch}"] = measure_latency(
                    m, th, batch)
        results[name] = entry

    # Federated communication: full-model upload + broadcast download.
    comm = {}
    for name, entry in results.items():
        per_client_round = entry["params"] * 4 * 2 / 1024 ** 2  # MB
        comm[name] = {
            "per_client_per_round_mb": per_client_round,
            "server_per_round_mb": per_client_round * N_CLIENTS,
            "per_client_full_run_mb": per_client_round * N_ROUNDS,
            "server_full_run_mb": per_client_round * N_CLIENTS * N_ROUNDS,
        }

    out = {
        "preprocessing": prep,
        "models": results,
        "federated": comm,
        "config": {"clients": N_CLIENTS, "rounds": N_ROUNDS,
                   "torch_threads_default": torch.get_num_threads(),
                   "device": "CPU"},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    p = prep
    lines = [
        "**Table. Deployment overhead on CPU (single vehicle, 0.2 s window, "
        "0.1 s stride).**",
        "",
        "| Item | ERM | DANN |",
        "|---|---:|---:|",
        f"| Parameters (fp32) | {results['ERM']['params']:,} "
        f"({results['ERM']['param_kb_fp32']:.1f} KB) | "
        f"{results['DANN']['params']:,} "
        f"({results['DANN']['param_kb_fp32']:.1f} KB) |",
        f"| Inference, 1 thread, batch 1 (median / p95) | "
        f"{results['ERM']['latency']['threads1_batch1']['median_ms']:.2f} / "
        f"{results['ERM']['latency']['threads1_batch1']['p95_ms']:.2f} ms | "
        f"{results['DANN']['latency']['threads1_batch1']['median_ms']:.2f} / "
        f"{results['DANN']['latency']['threads1_batch1']['p95_ms']:.2f} ms |",
        f"| Inference, 1 thread, batch 64 (per window) | "
        f"{results['ERM']['latency']['threads1_batch64']['per_window_ms']:.3f} ms | "
        f"{results['DANN']['latency']['threads1_batch64']['per_window_ms']:.3f} ms |",
        f"| Peak RSS, batch-64 forward (delta) | "
        f"{results['ERM']['rss']['rss_delta_mb']:.1f} MB | "
        f"{results['DANN']['rss']['rss_delta_mb']:.1f} MB |",
        f"| Federated upload+download, per client per round | "
        f"{comm['ERM']['per_client_per_round_mb']:.3f} MB | "
        f"{comm['DANN']['per_client_per_round_mb']:.3f} MB |",
        f"| Federated traffic, per client, 15 rounds | "
        f"{comm['ERM']['per_client_full_run_mb']:.2f} MB | "
        f"{comm['DANN']['per_client_full_run_mb']:.2f} MB |",
        f"| Federated server traffic, 4 clients x 15 rounds | "
        f"{comm['ERM']['server_full_run_mb']:.2f} MB | "
        f"{comm['DANN']['server_full_run_mb']:.2f} MB |",
        "",
        f"Preprocessing from raw frames: {p['feature_ms_per_window']:.2f} ms "
        f"per window for the 32-dimensional node features "
        f"({p['frames_per_window']:.0f} frames per window on this recording) "
        f"plus {p['graph_ms_per_window']:.2f} ms for top-5 graph construction, "
        f"{p['total_ms_per_window']:.2f} ms in total. With a 0.1 s stride the "
        f"detector must process 10 windows/s; one CPU core therefore runs at "
        f"about {1000 / p['total_ms_per_window'] / 10:.0f}x real time before "
        f"model inference, and inference adds "
        f"{results['ERM']['latency']['threads1_batch1']['per_window_ms']:.2f} ms "
        f"per window.",
        "",
        "> Microbenchmark only: desktop-class x86 CPU (PyTorch 2.15, 1 or 4 "
        "threads), not an automotive ECU. Values indicate order of magnitude "
        "and the relative cost of preprocessing versus inference; they are not "
        "a certification of on-vehicle latency.",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nJSON:", OUT_JSON)


if __name__ == "__main__":
    main()
