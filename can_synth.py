"""Synthetic CAN-bus stream generator for cross-vehicle intrusion detection.

Why synthetic: the public datasets (Car-Hacking, SynCAN) are large and the
sandbox network throttles GitHub to ~20 KB/s.  This generator reproduces the
structure that matters for the paper:

  - multiple vehicles with *different CAN ID maps* and signal semantics
    (the same physical signal sits on a different ID in each vehicle);
  - realistic periodic frames (10/20/50/100 ms) with jitter;
  - four attack families used in Car-Hacking / SynCAN:
      DoS        : flood the bus with one ID at 10x rate
      Fuzzy      : inject random IDs / random payloads
      RPM spoof  : overwrite the RPM signal while other signals look normal
      Gear spoof : overwrite the gear signal with an invalid value
      Speed spoof: drop speed to 0 while RPM stays high

Swapping in real data only requires replacing `generate_vehicle` with a CSV
reader that returns the same (ts, ids, payload, labels) arrays.
"""

import numpy as np

N_IDS = 20          # known CAN IDs per vehicle
OTHER_ID = N_IDS    # node that absorbs out-of-range IDs (fuzzy attack)
N_NODES = N_IDS + 1
N_SIGNALS = 16
# Keep the first six indices stable: existing synthetic experiments and the
# Car-Hacking loader rely on them.  can-train-and-test adds four families.
ATTACK_TYPES = [
    "normal", "dos", "fuzzy", "rpm", "gear", "speed",
    "interval", "standstill", "combined",
]
ATTACK_ID = {a: i for i, a in enumerate(ATTACK_TYPES)}

# per-signal scale so the value fits in uint16
SIGNAL_SCALE = np.array([
    300, 8, 600, 600, 600, 10000, 400, 300,
    5000, 3000, 3000, 3000, 300, 300, 300, 300,
], dtype=np.float32)

VEHICLES = {
    "A": dict(id_base=0x100, rpm_mean=1500, rpm_amp=700, vmax=100, noise=0.015, seed=11),
    "B": dict(id_base=0x200, rpm_mean=2300, rpm_amp=1100, vmax=130, noise=0.030, seed=22),
    "C": dict(id_base=0x300, rpm_mean=900, rpm_amp=450, vmax=70, noise=0.045, seed=33),
    "D": dict(id_base=0x400, rpm_mean=1800, rpm_amp=900, vmax=110, noise=0.025, seed=44),
}

BASE_PERIODS = np.array(
    [0.01] * 5 + [0.02] * 5 + [0.05] * 5 + [0.1] * 5, dtype=np.float64
)


def _signals(cfg, duration, rng, fs=100):
    """Generate a [T, 16] matrix of physical signals at `fs` Hz."""
    n = int(duration * fs)
    t = np.arange(n) / fs

    v = np.zeros(n)
    v[0] = rng.uniform(0, cfg["vmax"] * 0.5)
    for i in range(1, n):
        v[i] = v[i - 1] + rng.normal(0, 0.8)
    k = np.ones(50) / 50
    v = np.convolve(v, k, mode="same")
    v = np.clip(v, 0, cfg["vmax"])

    dv = np.gradient(v) * fs
    rpm = cfg["rpm_mean"] + cfg["rpm_amp"] * (v / cfg["vmax"]) + rng.normal(0, 60, n)
    rpm = np.clip(rpm, 0, 8000)
    gear = np.digitize(v, np.linspace(0, cfg["vmax"], 7)[1:-1]) + 1
    gear = np.clip(gear, 1, 6).astype(np.float64)

    S = np.zeros((n, N_SIGNALS), dtype=np.float64)
    S[:, 0] = v
    S[:, 1] = rpm
    S[:, 2] = np.clip(dv * 40, 0, 100) + rng.normal(0, 3, n)
    S[:, 3] = np.clip(-dv * 60, 0, 100) + rng.normal(0, 2, n)
    S[:, 4] = 50 + 30 * np.sin(2 * np.pi * t / 20.0) + rng.normal(0, 4, n)
    S[:, 5] = gear
    S[:, 6] = 80 + 25 * (rpm / 8000.0) + rng.normal(0, 1.5, n)
    S[:, 7] = np.clip(5 + 20 * (rpm / 8000.0) + rng.normal(0, 2, n), 0, 40)
    S[:, 8] = 12.0 + 0.6 * np.sin(2 * np.pi * t / 60.0) + rng.normal(0, 0.1, n)
    S[:, 9] = dv + rng.normal(0, 0.3, n)
    S[:, 10] = 0.3 * np.sin(2 * np.pi * t / 8.0) + rng.normal(0, 0.2, n)
    S[:, 11] = 5 * np.sin(2 * np.pi * t / 15.0) + rng.normal(0, 1.0, n)
    for j in range(4):
        S[:, 12 + j] = v + rng.normal(0, 1.0 + cfg["noise"] * 20, n)
    return S


def _to_payload(sig_a, sig_b, aux1, aux2):
    """Pack two uint16 signals + two aux words into 8 bytes."""
    out = np.zeros((len(sig_a), 8), dtype=np.uint8)
    a = sig_a.astype(np.uint16)
    b = sig_b.astype(np.uint16)
    out[:, 0] = a & 0xFF
    out[:, 1] = a >> 8
    out[:, 2] = b & 0xFF
    out[:, 3] = b >> 8
    out[:, 4] = aux1 & 0xFF
    out[:, 5] = aux1 >> 8
    out[:, 6] = aux2 & 0xFF
    out[:, 7] = aux2 >> 8
    return out


def _set_word(pay, mask, slot, value):
    """Overwrite one uint16 word in-place for the frames selected by `mask`."""
    value = int(np.clip(value, 0, 65535))
    pay[mask, 2 * slot] = value & 0xFF
    pay[mask, 2 * slot + 1] = value >> 8


def generate_vehicle(name, duration=400.0, n_attack_segments=30, seed=None):
    """Return ts, ids, payload, labels, atype, meta for one vehicle."""
    cfg = VEHICLES[name]
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
    S = _signals(cfg, duration, rng)

    # vehicle-specific signal -> ID permutation (the key cross-vehicle shift)
    perm = rng.permutation(N_SIGNALS // 2)
    periods = BASE_PERIODS * rng.uniform(0.9, 1.1, size=N_IDS)

    ts_parts, id_parts, pay_parts, lab_parts = [], [], [], []
    for k in range(N_IDS):
        n = int(duration / periods[k])
        tk = np.arange(n) * periods[k] + rng.normal(0, 0.1 * periods[k], n)
        tk = np.clip(tk, 0, duration - 1e-6)
        idx = np.clip((tk * 100).astype(int), 0, S.shape[0] - 1)
        p = perm[k % (N_SIGNALS // 2)]
        sa, sb = 2 * p, 2 * p + 1
        va = np.clip(S[idx, sa] * SIGNAL_SCALE[sa], 0, 65535)
        vb = np.clip(S[idx, sb] * SIGNAL_SCALE[sb], 0, 65535)
        aux1 = rng.integers(0, 65536, n, dtype=np.uint16)
        aux2 = rng.integers(0, 65536, n, dtype=np.uint16)
        ts_parts.append(tk)
        id_parts.append(np.full(n, k, dtype=np.int32))
        pay_parts.append(_to_payload(va, vb, aux1, aux2))
        lab_parts.append(np.zeros(n, dtype=np.int32))

    ts = np.concatenate(ts_parts)
    ids = np.concatenate(id_parts)
    pay = np.concatenate(pay_parts)
    labels = np.concatenate(lab_parts)

    # signal -> all (id, slot) pairs that carry it.  A physical signal is
    # duplicated across several IDs, so a spoof must corrupt *all* copies.
    sig_slots = {}
    for k in range(N_IDS):
        p = perm[k % (N_SIGNALS // 2)]
        sig_slots.setdefault(2 * p, []).append((k, 0))
        sig_slots.setdefault(2 * p + 1, []).append((k, 1))

    # Distribute attack segments across the train/val/test time ranges so that
    # every split contains all attack families (otherwise a short test split can
    # end up with almost no positives).
    n_tr = int(round(0.70 * n_attack_segments))
    n_va = int(round(0.10 * n_attack_segments))
    n_te = n_attack_segments - n_tr - n_va
    b1, b2 = 0.70 * duration, 0.80 * duration
    ranges = [
        (1.0, b1 - 3.0, n_tr),
        (b1 + 1.0, b2 - 3.0, n_va),
        (b2 + 1.0, duration - 3.0, n_te),
    ]

    def _balanced_types(n):
        base = np.array([1, 2, 3, 4, 5])
        t = np.tile(base, int(np.ceil(n / 5)))[:n]
        rng.shuffle(t)
        return t

    def _valid_start(lo, hi, a, tries=200):
        """Pick a spoof segment while the vehicle is in a state that makes the
        spoofed value physically impossible (moving for rpm/gear, revving for
        speed).  Otherwise the attack is indistinguishable from a parked car."""
        s = rng.uniform(lo, hi)
        for _ in range(tries):
            s = rng.uniform(lo, hi)
            i = int(np.clip(s * 100, 0, S.shape[0] - 1))
            j = int(np.clip((s + 2.0) * 100, 0, S.shape[0] - 1))
            speed = float(S[i:j, 0].mean())
            rpm = float(S[i:j, 1].mean())
            if a in (3, 4) and speed > 20.0:
                return s
            if a == 5 and speed > 25.0 and rpm > 1500.0:
                return s
            if a in (1, 2):
                return s
        return s

    starts_list, choices_list = [], []
    for lo, hi, n in ranges:
        if n <= 0:
            continue
        types = _balanced_types(n)
        st = np.array([_valid_start(lo, hi, int(a)) for a in types])
        starts_list.append(st)
        choices_list.append(types)
    starts = np.concatenate(starts_list)
    attack_choices = np.concatenate(choices_list)

    extra_ts, extra_ids, extra_pay, extra_lab = [], [], [], []
    for a, s in zip(attack_choices, starts):
        t0, t1 = float(s), float(s + 2.0)
        seg = (ts >= t0) & (ts < t1)

        if a in (3, 4, 5):  # rpm / gear / speed spoof
            target_sig = {3: 1, 4: 5, 5: 0}[a]
            for k, slot in sig_slots[target_sig]:
                m = seg & (ids == k)
                _set_word(pay, m, slot, 0)          # impossible value
            labels[seg] = a

        elif a == 1:  # DoS: flood the fastest ID at 1 ms
            k = 0
            n = int(2.0 / 0.001)
            tk = np.linspace(t0, t1, n, endpoint=False) + rng.normal(0, 2e-4, n)
            idx = np.clip((tk * 100).astype(int), 0, S.shape[0] - 1)
            p = perm[k % (N_SIGNALS // 2)]
            va = np.clip(S[idx, 2 * p] * SIGNAL_SCALE[2 * p], 0, 65535)
            vb = np.clip(S[idx, 2 * p + 1] * SIGNAL_SCALE[2 * p + 1], 0, 65535)
            pay_k = _to_payload(
                va, vb,
                rng.integers(0, 65536, n, dtype=np.uint16),
                rng.integers(0, 65536, n, dtype=np.uint16),
            )
            extra_ts.append(tk)
            extra_ids.append(np.full(n, k, dtype=np.int32))
            extra_pay.append(pay_k)
            extra_lab.append(np.full(n, 1, dtype=np.int32))

        else:  # fuzzy: random IDs and payloads at 1 ms
            n = int(2.0 / 0.001)
            tk = np.linspace(t0, t1, n, endpoint=False) + rng.normal(0, 2e-4, n)
            rid = rng.integers(0, 0x7FF, n)
            pay_f = rng.integers(0, 256, (n, 8), dtype=np.uint8)
            extra_ts.append(tk)
            extra_ids.append(rid.astype(np.int32))
            extra_pay.append(pay_f)
            extra_lab.append(np.full(n, 2, dtype=np.int32))

    if extra_ts:
        ts = np.concatenate([ts] + extra_ts)
        ids = np.concatenate([ids] + extra_ids)
        pay = np.concatenate([pay] + extra_pay)
        labels = np.concatenate([labels] + extra_lab)

    order = np.argsort(ts, kind="mergesort")
    ts, ids, pay, labels = ts[order], ids[order], pay[order], labels[order]
    atype = np.zeros_like(ids)
    atype[:] = labels
    return ts, ids, pay, labels, atype, dict(name=name, duration=duration)


def vehicle_stats(ts, ids, labels):
    n = len(ts)
    dur = ts[-1] - ts[0]
    out = {"frames": n, "rate": n / dur, "attack_frac": float((labels > 0).mean())}
    for a in range(1, len(ATTACK_TYPES)):
        out[ATTACK_TYPES[a]] = int((labels == a).sum())
    return out


if __name__ == "__main__":
    for v in VEHICLES:
        ts, ids, pay, labels, atype, meta = generate_vehicle(v)
        print(v, vehicle_stats(ts, ids, labels))
