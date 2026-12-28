"""Window -> graph features for CAN intrusion detection.

Each 0.2 s window becomes one graph:
  nodes  = CAN IDs seen in the window (plus one "other" node for unknown IDs)
  X      = 14 ID-agnostic per-node statistics (rate, payload moments, timing,
           byte entropy, periodicity).  Deliberately *no* one-hot ID, so the
           representation can transfer across vehicles with different ID maps.
  A      = row-normalised temporal co-occurrence of consecutive frames.
  y      = 1 if >=10% of frames in the window carry an attack label.
"""

import numpy as np

from can_synth import N_IDS, OTHER_ID, N_NODES

WIN = 0.2
STRIDE = 0.1
N_FEAT = 32
ATTACK_FRAC = 0.30


def _window_graph(ids_w, pay_w, ts_w, n_nodes=N_NODES):
    X = np.zeros((n_nodes, N_FEAT), dtype=np.float32)
    vals = (
        pay_w[:, 0::2].astype(np.float32)
        + 256.0 * pay_w[:, 1::2].astype(np.float32)
    ) / 65535.0

    for k in range(n_nodes):
        m = ids_w == k
        c = int(m.sum())
        if c == 0:
            continue
        v = vals[m]
        dt = np.diff(ts_w[m])
        X[k, 0] = 1.0
        X[k, 1] = np.log1p(c) / 5.0
        X[k, 2:6] = v.mean(0)
        X[k, 6:10] = v.std(0)
        X[k, 10] = min(dt.mean() * 100.0, 20.0) if len(dt) else 0.0
        X[k, 11] = min(dt.std() * 100.0, 20.0) if len(dt) else 0.0
        b = pay_w[m].ravel()
        hist = np.bincount(b, minlength=256).astype(np.float32)
        p = hist / hist.sum()
        nz = p[p > 0]
        X[k, 12] = -np.sum(nz * np.log2(nz)) / 8.0
        X[k, 13] = min(dt.std() / (dt.mean() + 1e-6), 10.0) if len(dt) else 0.0

        # --- features that expose single-signal spoofing ---
        X[k, 14:18] = v.min(0)
        X[k, 18:22] = v.max(0)
        X[k, 22:26] = (
            np.abs(np.diff(v, axis=0)).mean(0) if len(v) > 1 else 0.0
        )
        mu = v.mean(0)
        X[k, 26] = float(np.clip(np.log((mu[0] + 1e-3) / (mu[1] + 1e-3)), -5, 5))
        X[k, 27] = float(np.clip(np.log((mu[2] + 1e-3) / (mu[3] + 1e-3)), -5, 5))
        X[k, 28:32] = v.max(0) - v.min(0)

    A = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    if len(ids_w) > 1:
        np.add.at(A, (ids_w[:-1], ids_w[1:]), 1.0)
        A = A + A.T
    A += np.eye(n_nodes, dtype=np.float32)
    A /= np.maximum(A.sum(1, keepdims=True), 1e-6)
    return X, A


def build_windows(ts, ids, pay, labels, win=WIN, stride=STRIDE, n_ids=N_IDS,
                  max_windows=0):
    """Convert one vehicle's frame stream into graph windows.

    `n_ids` is the size of the per-vehicle vocabulary.  IDs must already be
    mapped into 0..n_ids-1 (see `id_vocab` / `apply_id_vocab`); anything
    outside that range collapses into the shared "other" node n_ids.

    `max_windows` uniformly subsamples window *starts* before any feature work,
    which keeps long benign recordings from dominating the runtime.
    """
    n_nodes = n_ids + 1
    order = np.argsort(ts, kind="mergesort")
    ts, ids, pay, labels = ts[order], ids[order], pay[order], labels[order]
    ids = np.where(ids < n_ids, ids, n_ids).astype(np.int32)

    t0, t1 = float(ts[0]), float(ts[-1])
    starts = np.arange(t0, t1 - win, stride)
    if max_windows and len(starts) > max_windows:
        starts = starts[np.unique(
            np.linspace(0, len(starts) - 1, max_windows).astype(int)
        )]
    Xs, As, ys, ats, ts_out = [], [], [], [], []

    for s in starts:
        e = s + win
        i0 = np.searchsorted(ts, s, "left")
        i1 = np.searchsorted(ts, e, "right")
        if i1 - i0 < 8:
            continue
        ids_w = ids[i0:i1]
        pay_w = pay[i0:i1]
        ts_w = ts[i0:i1]
        lab_w = labels[i0:i1]
        X, A = _window_graph(ids_w, pay_w, ts_w, n_nodes)
        frac = float((lab_w > 0).mean())
        y = 1 if frac >= ATTACK_FRAC else 0
        if y:
            vals, cnts = np.unique(lab_w[lab_w > 0], return_counts=True)
            at = int(vals[cnts.argmax()])
        else:
            at = 0
        Xs.append(X)
        As.append(A)
        ys.append(y)
        ats.append(at)
        ts_out.append(s)

    return (
        np.stack(Xs).astype(np.float32),
        np.stack(As).astype(np.float32),
        np.array(ys, dtype=np.int64),
        np.array(ats, dtype=np.int64),
        np.array(ts_out, dtype=np.float64),
    )


def id_vocab(ids, labels=None, n_ids=N_IDS):
    """Frequency-rank vocabulary built from *benign* frames of one vehicle.

    Returns ``{raw_id: node}`` with node in 0..n_ids-1.  Attack-injected IDs
    are excluded so a fuzzy attack cannot crowd out the real bus.  The "other"
    node is index n_ids, matching the synthetic convention (N_IDS=20).
    """
    ids = np.asarray(ids)
    if labels is not None:
        sel = np.asarray(labels) == 0
        if sel.any():
            ids = ids[sel]
    vals, counts = np.unique(ids, return_counts=True)
    order = np.argsort(-counts, kind="mergesort")
    keep = vals[order[:n_ids]]
    return {int(v): i for i, v in enumerate(keep)}


def apply_id_vocab(ids, vocab, n_ids=N_IDS):
    """Map raw IDs through `vocab`; unknown IDs become the "other" node."""
    ids = np.asarray(ids)
    other = n_ids
    out = np.full(len(ids), other, dtype=np.int32)
    if not vocab:
        return out
    max_id = max(vocab)
    # Standard 11-bit CAN IDs make a LUT cheap; fall back for huge IDs.
    if max_id <= 1_000_000:
        lut = np.full(max_id + 1, other, dtype=np.int32)
        for raw, node in vocab.items():
            lut[raw] = node
        safe = np.minimum(ids, max_id)
        out = np.where(ids <= max_id, lut[safe], other).astype(np.int32)
    else:
        for raw, node in vocab.items():
            out[ids == raw] = node
    return out


def topk_adjacency(A, k=5):
    """Keep the k strongest transitions per node (plus self-loops).

    The raw co-occurrence graph is almost complete; a dense `A @ H` averages a
    node with the whole bus and erases single-ID anomalies.  Top-k sparsifies
    the graph and keeps local temporal context.
    """
    idx = np.argpartition(A, -k, axis=-1)[..., -k:]
    mask = np.zeros_like(A, dtype=bool)
    np.put_along_axis(mask, idx, True, axis=-1)
    A2 = np.where(mask, A, 0.0)
    A2 = A2 + np.eye(A.shape[-1], dtype=np.float32)[None]
    A2 /= np.maximum(A2.sum(-1, keepdims=True), 1e-6)
    return A2.astype(np.float32)


def feature_stats(X):
    """Per-feature mean/std from training windows; presence flag stays binary."""
    flat = X.reshape(-1, X.shape[-1])
    mu = flat.mean(0).astype(np.float32)
    sd = np.maximum(flat.std(0), 1e-3).astype(np.float32)
    mu[0], sd[0] = 0.0, 1.0
    return mu, sd


def normalize(X, mu, sd):
    return ((X - mu) / sd).astype(np.float32)


def time_split(ts_win, frac=(0.70, 0.10, 0.20)):
    n = len(ts_win)
    i1 = int(n * frac[0])
    i2 = int(n * (frac[0] + frac[1]))
    return (
        np.arange(0, i1),
        np.arange(i1, i2),
        np.arange(i2, n),
    )


def purge_split_boundaries(ts_win, tr, va, te, win=WIN):
    """Drop windows that straddle a split boundary.

    Windows start every ``stride`` seconds and span ``win`` seconds, so the
    last window of an earlier split can overlap the first window of the next
    split.  Keep only windows whose ``[start, start + win)`` interval ends at
    or before the next split's first window start.  Later splits start at or
    after the boundary, so no backward purge is needed.
    """
    ts = np.asarray(ts_win)
    if len(va):
        t_val = float(ts[va[0]])
        tr = tr[ts[tr] + win <= t_val]
    if len(te):
        t_test = float(ts[te[0]])
        va = va[ts[va] + win <= t_test]
    return tr, va, te


def build_vehicle(name, duration=400.0, n_attack_segments=50):
    from can_synth import generate_vehicle

    ts, ids, pay, labels, _, _ = generate_vehicle(
        name, duration=duration, n_attack_segments=n_attack_segments
    )
    X, A, y, at, tw = build_windows(ts, ids, pay, labels)
    tr, va, te = time_split(tw)
    return dict(X=X, A=A, y=y, at=at, ts=tw, tr=tr, va=va, te=te)


def summarize(d):
    out = {"windows": int(len(d["y"])), "pos_frac": float(d["y"].mean())}
    for split, idx in (("train", d["tr"]), ("val", d["va"]), ("test", d["te"])):
        out[split] = {
            "n": int(len(idx)),
            "pos_frac": float(d["y"][idx].mean()) if len(idx) else 0.0,
        }
    return out


if __name__ == "__main__":
    import time

    for v in ["A", "B", "C", "D"]:
        t = time.time()
        d = build_vehicle(v)
        print(v, summarize(d), f"{time.time() - t:.1f}s")
