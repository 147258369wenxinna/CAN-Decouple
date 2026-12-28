"""Unified loaders for real CAN intrusion-detection datasets.

Every loader returns the *same* five arrays, so the existing feature pipeline
(`features.build_windows`) can consume real data without changes:

    ts      float64 [N]        timestamp in seconds, sorted ascending
    ids     int32   [N]        arbitration ID (decimal)
    payload uint8   [N, 8]     8 data bytes (missing bytes are zero-filled)
    labels  int64   [N]        1 = attack frame, 0 = normal frame
    atype   int64   [N]        0 normal, 1 dos, 2 fuzzy, 3 rpm, 4 gear, 5 speed,
                               6 interval, 7 standstill, 8 combined

Supported datasets
    carchacking  HCRL Car-Hacking CSVs (DoS / Fuzzy / RPM / gear / normal)
    syncan       SynCAN sequence CSVs (Time, ID, signals..., Label)
    ctt          can-train-and-test CSVs (4 real vehicles, 8 attack families)

Typical use
    >>> import load_real
    >>> d = load_real.load("carchacking", root="data/raw")
    >>> load_real.validate(d)
    >>> w = load_real.windows(d)          # -> X, A, y, at, tr/va/te

Design notes
    - Car-Hacking already stores 8 raw bytes, so the payload maps 1:1.
    - SynCAN stores physical signals, not bytes.  We quantise the first four
      signals to uint16 (two bytes each) purely to satisfy the shared
      byte-level contract.  Replace `_syncan_payload` with a signal-native
      path if you later want to keep full precision.
    - `atype` is derived from the file name for Car-Hacking (the dataset ships
      one attack family per file) and from the AttackType column for SynCAN
      when present.  Unknown attack families are mapped to 1 (generic).
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

from can_synth import ATTACK_ID, ATTACK_TYPES

REQUIRED_KEYS = ("ts", "ids", "payload", "labels", "atype")
PAYLOAD_BYTES = 8

# File-name keyword -> attack type index (matches can_synth.ATTACK_TYPES).
_FILE_ATTACK = {
    "dos": 1,
    "fuzzy": 2,
    "rpm": 3,
    "gear": 4,
    "speed": 5,
    "normal": 0,
}

# SynCAN ships one attack family per test file and has no AttackType column.
# The mapping below is nominal: it only separates families for the
# leave-one-family-out protocol.  W2 revisits the semantics.
_SYNCAN_ATTACK = {
    "flooding": 1,
    "suppress": 2,
    "plateau": 3,
    "continuous": 4,
    "playback": 5,
}

# SynCAN IDs are strings ("id1".."id10").  Offset them so they can never
# collide with a Car-Hacking arbitration ID in the shared top-20 vocabulary.
_SYNCAN_ID_OFFSET = 10000

# can-train-and-test: the parent directory names the attack family.
_CTT_DIR_ATTACK = {
    "attack-free": 0,
    "extra-attack-free": 0,
    "dos-attacks": 1,
    "fuzzing-attacks": 2,
    "rpm-attacks": 3,
    "gear-attacks": 4,
    "speed-attacks": 5,
    "interval-attacks": 6,
    "standstill-attacks": 7,
    "combined-attacks": 8,
}
_CTT_VEHICLES = (
    "2011-chevrolet-impala",
    "2011-chevrolet-traverse",
    "2016-chevrolet-silverado",
    "2017-subaru-forester",
)

_ALIASES = {
    "carchacking": "carchacking",
    "car-hacking": "carchacking",
    "car_hacking": "carchacking",
    "hcrl": "carchacking",
    "syncan": "syncan",
    "syn-can": "syncan",
    "ctt": "ctt",
    "cantt": "ctt",
    "can-train-and-test": "ctt",
}


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load(name: str, root: str = "data/raw", **kwargs) -> dict:
    """Load a dataset by short name.  Returns the five-array contract."""
    key = _ALIASES.get(name.lower().strip())
    if key is None:
        raise ValueError(
            f"unknown dataset {name!r}; choose from {sorted(_ALIASES)}"
        )
    if key == "carchacking":
        return load_carchacking(root, **kwargs)
    if key == "ctt":
        return load_ctt(root, **kwargs)
    return load_syncan(root, **kwargs)


def validate(d: dict) -> bool:
    """Check the unified contract; raise ValueError with a precise reason."""
    missing = [k for k in REQUIRED_KEYS if k not in d]
    if missing:
        raise ValueError(f"missing keys: {missing}")

    n = len(d["ts"])
    for k in REQUIRED_KEYS:
        if len(d[k]) != n:
            raise ValueError(f"{k} has length {len(d[k])}, expected {n}")

    pay = np.asarray(d["payload"])
    if pay.ndim != 2 or pay.shape[1] != PAYLOAD_BYTES:
        raise ValueError(f"payload must be [N, {PAYLOAD_BYTES}], got {pay.shape}")
    if np.asarray(d["ids"]).min() < 0:
        raise ValueError("ids must be non-negative")
    labels = np.unique(np.asarray(d["labels"]))
    if not np.all(np.isin(labels, (0, 1))):
        raise ValueError(f"labels must be 0/1, got {labels.tolist()}")
    ts = np.asarray(d["ts"])
    if n > 1 and np.any(np.diff(ts) < 0):
        raise ValueError("ts must be sorted ascending")
    atype = np.unique(np.asarray(d["atype"]))
    if atype.min() < 0 or atype.max() >= len(ATTACK_TYPES):
        raise ValueError(f"atype out of range 0..{len(ATTACK_TYPES) - 1}")
    return True


def windows(d: dict, **kwargs) -> dict:
    """Turn a loaded dataset into the dict consumed by the training code."""
    from features import build_windows, time_split

    validate(d)
    X, A, y, at, tw = build_windows(
        d["ts"], d["ids"], d["payload"], d["labels"], **kwargs
    )
    tr, va, te = time_split(tw)
    return dict(X=X, A=A, y=y, at=at, ts=tw, tr=tr, va=va, te=te)


# --------------------------------------------------------------------------- #
# Car-Hacking
# --------------------------------------------------------------------------- #
def load_carchacking(root: str = "data/raw", max_files: int | None = None,
                     files: list[str] | None = None) -> dict:
    if files is None:
        files = _find_csvs(root, ("dos", "fuzzy", "rpm", "gear", "normal"))
    if max_files:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(
            f"no Car-Hacking CSV found under {root!r}. Expected files such as "
            "DoS_dataset.csv / Fuzzy_dataset.csv / RPM_dataset.csv / "
            "gear_dataset.csv / normal_run_data.csv. "
            "See data/raw/README.md."
        )

    parts, meta_files = [], []
    for path in files:
        part = _parse_carchacking_file(path)
        if part is None:
            continue
        parts.append(part)
        meta_files.append(os.path.basename(path))
    if not parts:
        raise ValueError(f"found CSV files under {root!r} but none could be parsed")

    d = _concat(parts)
    d["meta"] = {
        "dataset": "carchacking",
        "files": meta_files,
        "n_frames": int(len(d["ts"])),
        "n_attack": int(d["labels"].sum()),
    }
    return d


def _count_lines(path: str) -> int:
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def _parse_carchacking_file(path: str) -> dict | None:
    """Stream a Car-Hacking CSV.

    The official files are headerless, store IDs as hex *without* a 0x prefix
    ("0316" = 0x316), and have variable row width because DLC ranges from 0 to
    8.  pandas cannot read these ragged rows, so parse line by line.
    """
    atype = _attack_from_filename(os.path.basename(path))
    n = _count_lines(path)
    if n == 0:
        return None

    ts = np.empty(n, dtype=np.float64)
    ids = np.empty(n, dtype=np.int32)
    payload = np.zeros((n, PAYLOAD_BYTES), dtype=np.uint8)
    labels = np.empty(n, dtype=np.int64)
    k = 0

    with open(path, "r", errors="ignore", newline="") as f:
        for line in f:
            parts = line.rstrip("\r\n").split(",")
            if len(parts) < 4:
                continue
            try:
                t = float(parts[0])
                cid = int(parts[1].strip(), 16)
                dlc = int(parts[2])
            except ValueError:
                continue  # header or malformed line
            dlc = min(max(dlc, 0), PAYLOAD_BYTES)
            for j in range(dlc):
                try:
                    # DATA bytes are two-digit hex ("fe", "21", "05").
                    payload[k, j] = int(parts[3 + j], 16) & 0xFF
                except (IndexError, ValueError):
                    break
            flag = parts[3 + dlc] if len(parts) > 3 + dlc else parts[-1]
            labels[k] = 1 if flag.strip().upper() == "T" else 0
            ts[k] = t
            ids[k] = cid
            k += 1

    if k == 0:
        return None
    ts, ids, payload, labels = ts[:k], ids[:k], payload[:k], labels[:k]
    atype_arr = np.where(labels == 1, atype if atype > 0 else 1, 0).astype(np.int64)
    keep = np.isfinite(ts)
    return {
        "ts": ts[keep], "ids": ids[keep], "payload": payload[keep],
        "labels": labels[keep], "atype": atype_arr[keep],
    }


# --------------------------------------------------------------------------- #
# can-train-and-test (CT&T)
# --------------------------------------------------------------------------- #
def load_ctt(root: str = "data/raw/ctt", vehicles=None, families=None,
             max_frames: int | None = None, files: list[str] | None = None,
             per_vehicle: bool = False):
    """Load can-train-and-test CSVs into the five-array contract.

    CSV columns: ``timestamp, arbitration_id, data_field``.
    - timestamp is seconds (float);
    - arbitration_id is hex without ``0x`` (e.g. ``"6CF"``);
    - data_field is a variable-length hex string (0..8 bytes).

    CT&T has four vehicles and ten recording directories.  Window building
    must never mix frames from two vehicles (or two unrelated recordings), so
    this loader is deliberately **single-vehicle** by default: pass one
    vehicle, or ``per_vehicle=True`` to get ``{vehicle: contract}``.

    Recordings are stacked on a common timeline with a 1 s gap, so a 0.2 s
    window can never straddle two files.  Time-based train/val/test splits
    must therefore be done per recording in the experiment code, not on the
    stacked timeline.
    """
    if isinstance(vehicles, str):
        vehicles = [vehicles]
    if isinstance(families, str):
        families = [x.strip() for x in families.split(",") if x.strip()]

    if files is None:
        entries = _discover_ctt_files(root, vehicles, families)
    else:
        entries = _ctt_entries_from_files(files, root)

    found = sorted({e[1] for e in entries})
    if per_vehicle:
        return {
            v: load_ctt(root, vehicles=[v], families=families,
                        max_frames=max_frames,
                        files=[e[0] for e in entries if e[1] == v])
            for v in found
        }
    if len(found) > 1:
        raise ValueError(
            "load_ctt is single-vehicle; got "
            f"{found}. Pass vehicles=[...] or per_vehicle=True."
        )

    parts, meta_files, offset = [], [], 0.0
    for path, veh, fam_dir, atype in entries:
        part = _parse_ctt_file(path, atype)
        if part is None or len(part["ts"]) == 0:
            continue
        span = float(part["ts"][-1] - part["ts"][0])
        part["ts"] = part["ts"] - part["ts"][0] + offset
        offset += span + 1.0
        parts.append(part)
        meta_files.append(os.path.relpath(path, root))

    if not parts:
        raise ValueError(f"found CT&T CSVs under {root!r} but none parsed")

    d = _concat(parts)
    if max_frames is not None:
        d = {k: v[:max_frames] for k, v in d.items()}
    d["meta"] = {
        "dataset": "ctt",
        "vehicle": found[0] if found else None,
        "vehicles": found,
        "families": sorted({ATTACK_TYPES[e[3]] for e in entries}),
        "files": meta_files,
        "n_frames": int(len(d["ts"])),
        "n_attack": int(d["labels"].sum()),
    }
    validate(d)
    return d


def _discover_ctt_files(root: str, vehicles, families) -> list[tuple]:
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f"CT&T root {root!r} not found. Run "
            "`python3 scripts/download_ctt.py --out data/raw/ctt` first."
        )
    want_atypes = None
    if families:
        unknown = [f for f in families if f.lower() not in ATTACK_ID]
        if unknown:
            raise ValueError(
                f"unknown families {unknown}; choose from {ATTACK_TYPES}"
            )
        want_atypes = {ATTACK_ID[f.lower()] for f in families}

    out, skipped = [], set()
    pattern = os.path.join(root, "**", "*.csv")
    for path in sorted(glob.glob(pattern, recursive=True)):
        rel = os.path.relpath(path, root)
        parts = rel.split(os.sep)
        if len(parts) < 3:
            continue
        veh, fam_dir = parts[0], parts[1].lower()
        if vehicles and veh not in vehicles:
            continue
        atype = _CTT_DIR_ATTACK.get(fam_dir)
        if atype is None:
            if fam_dir not in skipped:
                skipped.add(fam_dir)
                print(f"[load_ctt] skip unknown directory {fam_dir!r} "
                      f"(e.g. {rel})", file=sys.stderr)
            continue
        if want_atypes is not None and atype not in want_atypes:
            continue
        out.append((path, veh, fam_dir, atype))

    if not out:
        raise FileNotFoundError(
            f"no CT&T CSV matched vehicles={vehicles} families={families} "
            f"under {root!r}"
        )
    return out


def _ctt_entries_from_files(files, root: str) -> list[tuple]:
    out = []
    for path in files:
        rel = os.path.relpath(path, root)
        parts = rel.split(os.sep)
        if len(parts) < 3:
            raise ValueError(f"{path!r} is not <vehicle>/<family>/<file>.csv")
        veh, fam_dir = parts[0], parts[1].lower()
        atype = _CTT_DIR_ATTACK.get(fam_dir)
        if atype is None:
            raise ValueError(f"unknown CT&T family directory {fam_dir!r}")
        out.append((path, veh, fam_dir, atype))
    return out


def _parse_ctt_file(path: str, atype: int) -> dict | None:
    """Parse one CT&T CSV.  Raises ValueError with file+row on bad hex."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if df.empty:
        return None
    cols = {str(c).strip().lower(): c for c in df.columns}
    need = ("timestamp", "arbitration_id", "data_field")
    missing = [c for c in need if c not in cols]
    if missing:
        raise ValueError(
            f"{path}: missing columns {missing}; got {list(df.columns)}"
        )

    ts = pd.to_numeric(df[cols["timestamp"]], errors="coerce").to_numpy(
        np.float64)
    n = len(df)

    ids = np.empty(n, dtype=np.int32)
    for i, raw in enumerate(df[cols["arbitration_id"]].to_numpy()):
        s = str(raw).strip().lower()
        if s.startswith("0x"):
            s = s[2:]
        try:
            ids[i] = int(s, 16)
        except ValueError as exc:
            raise ValueError(
                f"{path}: bad arbitration_id {raw!r} at row {i + 2}"
            ) from exc

    payload = np.zeros((n, PAYLOAD_BYTES), dtype=np.uint8)
    for i, raw in enumerate(df[cols["data_field"]].to_numpy()):
        s = str(raw).strip().lower()
        if s.startswith("0x"):
            s = s[2:]
        if s in ("", "nan", "none", "null"):
            continue
        if len(s) % 2:
            s = "0" + s
        try:
            b = bytes.fromhex(s)
        except ValueError as exc:
            raise ValueError(
                f"{path}: bad data_field {raw!r} at row {i + 2}"
            ) from exc
        if len(b) > PAYLOAD_BYTES:
            b = b[:PAYLOAD_BYTES]
        payload[i, :len(b)] = np.frombuffer(b, dtype=np.uint8)

    labels = np.full(n, 1 if atype > 0 else 0, dtype=np.int64)
    atype_arr = np.full(n, atype, dtype=np.int64)

    keep = np.isfinite(ts)
    ts, ids, payload = ts[keep], ids[keep], payload[keep]
    labels, atype_arr = labels[keep], atype_arr[keep]
    order = np.argsort(ts, kind="mergesort")
    return {
        "ts": ts[order], "ids": ids[order], "payload": payload[order],
        "labels": labels[order], "atype": atype_arr[order],
    }


# --------------------------------------------------------------------------- #
# SynCAN
# --------------------------------------------------------------------------- #
def load_syncan(root: str = "data/raw", max_files: int | None = None,
                files: list[str] | None = None) -> dict:
    if files is None:
        files = _find_csvs(root, ("syncan", "train", "test", "sequence", "seq"))
        # Prefer files under a directory literally named SynCAN.
        syncan_dir = [f for f in files if "syncan" in f.lower()]
        if syncan_dir:
            files = syncan_dir
    if max_files:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(
            f"no SynCAN CSV found under {root!r}. Expected sequence files with "
            "columns Time, ID, signals..., Label (and optionally AttackType). "
            "See data/raw/README.md."
        )

    parts, meta_files = [], []
    for path in files:
        part = _parse_syncan_file(path)
        if part is None:
            continue
        parts.append(part)
        meta_files.append(os.path.basename(path))
    if not parts:
        raise ValueError(f"found CSV files under {root!r} but none looked like SynCAN")

    d = _concat(parts)
    d["meta"] = {
        "dataset": "syncan",
        "files": meta_files,
        "n_frames": int(len(d["ts"])),
        "n_attack": int(d["labels"].sum()),
    }
    return d


def _parse_syncan_file(path: str) -> dict | None:
    df = pd.read_csv(path, low_memory=False)
    cols = {str(c).strip().lower(): c for c in df.columns}
    ts_col = _pick(cols, ("time", "timestamp", "ts"))
    id_col = _pick(cols, ("id", "can_id", "arbitration_id", "canid"))
    lab_col = _pick(cols, ("label", "attack", "flag"))
    if ts_col is None or id_col is None or lab_col is None:
        return None

    skip = {ts_col, id_col, lab_col}
    at_col = _pick(cols, ("attacktype", "attack_type", "atype"))
    if at_col is not None:
        skip.add(at_col)
    signal_cols = [
        c for c in df.columns
        if c not in skip and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not signal_cols:
        return None

    ts = pd.to_numeric(df[ts_col], errors="coerce").to_numpy(np.float64)
    ids = _parse_ids(df[id_col], style="syncan")
    labels = _parse_labels(df[lab_col])
    payload = _syncan_payload(df[signal_cols].to_numpy(np.float64))

    if at_col is not None:
        raw = pd.to_numeric(df[at_col], errors="coerce").fillna(0).to_numpy()
        # SynCAN uses 0 for normal and 1..N for attack families; clamp into
        # our 0..5 namespace so downstream code never sees an out-of-range id.
        atype = np.where(labels == 1, np.clip(raw, 1, len(ATTACK_TYPES) - 1), 0)
    else:
        # No AttackType column: recover the family from the file name
        # (test_flooding, test_plateau, ...).
        fam = _attack_from_syncan_filename(os.path.basename(path))
        atype = np.where(labels == 1, fam, 0)

    keep = np.isfinite(ts)
    return {
        "ts": ts[keep], "ids": ids[keep], "payload": payload[keep],
        "labels": labels[keep], "atype": atype[keep].astype(np.int64),
    }


def _syncan_payload(signals: np.ndarray) -> np.ndarray:
    """Quantise up to four signals to uint16 pairs (8 bytes total)."""
    n = len(signals)
    payload = np.zeros((n, PAYLOAD_BYTES), dtype=np.uint8)
    for j in range(min(4, signals.shape[1])):
        x = signals[:, j]
        lo, hi = np.nanmin(x), np.nanmax(x)
        if not np.isfinite(lo) or hi <= lo:
            continue
        q = np.round((x - lo) / (hi - lo) * 65535.0).astype(np.uint16)
        payload[:, 2 * j] = (q >> 8).astype(np.uint8)
        payload[:, 2 * j + 1] = (q & 0xFF).astype(np.uint8)
    return payload


# --------------------------------------------------------------------------- #
# Per-file discovery (used by the real-data experiments)
# --------------------------------------------------------------------------- #
def list_sources(root: str = "data/raw") -> list[tuple[str, str]]:
    """Discover parseable CSVs under `root` without loading them.

    Returns a sorted list of `(dataset, path)`.  The dataset is guessed from
    the header line, so unrelated CSVs dropped in `data/raw` are ignored.
    """
    out = []
    if not os.path.isdir(root):
        return out
    for path in sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)):
        ds = _sniff_dataset(path)
        if ds is not None:
            out.append((ds, path))
    return out


def load_file(path: str, dataset: str | None = None) -> dict:
    """Load a single CSV into the five-array contract.

    Tries the Car-Hacking parser first (its header is unambiguous), then the
    SynCAN parser.  Raises ValueError if neither can parse the file.
    """
    parsers = [
        ("carchacking", _parse_carchacking_file),
        ("syncan", _parse_syncan_file),
    ]
    if dataset is not None:
        parsers = [p for p in parsers if p[0] == dataset]
    errors = []
    for ds, parser in parsers:
        try:
            part = parser(path)
        except Exception as exc:  # malformed CSV: try the next parser
            errors.append(f"{ds}: {exc}")
            continue
        if part is not None and len(part["ts"]) > 0:
            validate(part)
            part["meta"] = {
                "dataset": ds,
                "file": os.path.basename(path),
                "n_frames": int(len(part["ts"])),
                "n_attack": int(part["labels"].sum()),
            }
            return part
        errors.append(f"{ds}: not parseable")
    raise ValueError(f"could not parse {path!r} ({'; '.join(errors)})")


def to_seconds(ts, unit: str = "auto") -> np.ndarray:
    """Convert a timestamp column to seconds.

    `auto` assumes CAN timestamps are in seconds unless the median gap is
    implausibly large.  Pass an explicit unit when the heuristic is wrong.
    """
    ts = np.asarray(ts, dtype=np.float64)
    if unit == "s":
        return ts
    if unit == "ms":
        return ts / 1e3
    if unit == "us":
        return ts / 1e6
    if len(ts) < 3:
        return ts
    dt = float(np.median(np.diff(np.sort(ts))))
    if dt > 500.0:
        return ts / 1e6
    if dt > 1.0:
        return ts / 1e3
    return ts


def _sniff_dataset(path: str) -> str | None:
    try:
        with open(path, "r", errors="ignore") as f:
            first = f.readline()
    except OSError:
        return None
    fields = [x.strip().strip('"').lower() for x in first.rstrip("\n").split(",")]
    if not fields or not any(fields):
        return None
    if "flag" in fields or any(f.startswith("data") for f in fields):
        return "carchacking"
    if ("time" in fields or "timestamp" in fields) and "label" in fields:
        return "syncan"
    try:  # headerless positional Car-Hacking: first field is numeric
        float(fields[0])
        return "carchacking"
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _find_csvs(root: str, keywords: tuple[str, ...]) -> list[str]:
    if not os.path.isdir(root):
        return []
    found = []
    for path in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        base = os.path.basename(path).lower()
        parent = os.path.dirname(path).lower()
        if any(k in base or k in parent for k in keywords):
            found.append(path)
    return sorted(found)


def _has_header(path: str) -> bool:
    """Header if the first line contains a known column name."""
    try:
        with open(path, "r", errors="ignore") as f:
            first = f.readline()
    except OSError:
        return True

    known = {
        "timestamp", "time", "ts", "id", "can_id", "canid", "dlc",
        "flag", "flag r/t", "label", "class", "attack", "attacktype",
        "attack_type", "atype",
    }
    fields = [f.strip().strip('"').lower() for f in first.rstrip("\n").split(",")]
    return any(f in known or f.startswith("data") or f.startswith("signal")
               for f in fields)


def _pick(cols: dict, names: tuple[str, ...]):
    for name in names:
        if name in cols:
            return cols[name]
    for key, original in cols.items():
        if any(name in key for name in names):
            return original
    return None


def _pick_data_cols(columns) -> list:
    out = []
    for c in columns:
        key = str(c).strip().lower().replace(" ", "")
        if key.startswith("data") or key.startswith("d") and key[1:].isdigit():
            out.append(c)
    return out[:PAYLOAD_BYTES]


def _parse_ids(series, style: str = "auto") -> np.ndarray:
    """Parse CAN IDs.

    style="hex"     Car-Hacking: IDs are hex *without* a 0x prefix ("0316").
    style="syncan"  SynCAN: IDs are strings "id1".."id10"; offset by 10000.
    style="auto"    "0x.." is hex, "idN" is SynCAN, everything else decimal.
    """
    def one(v):
        s = str(v).strip()
        m = re.fullmatch(r"id\s*(\d+)", s, re.I)
        if m:
            return _SYNCAN_ID_OFFSET + int(m.group(1))
        if style == "hex":
            try:
                return int(s, 16)
            except ValueError:
                return -1
        try:
            return int(s, 16) if s.lower().startswith("0x") else int(float(s))
        except (TypeError, ValueError):
            return -1

    ids = np.array([one(v) for v in series], dtype=np.int64)
    return np.maximum(ids, 0).astype(np.int32)


def _parse_bytes(series) -> np.ndarray:
    x = pd.to_numeric(series, errors="coerce").fillna(0).to_numpy(np.float64)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def _parse_labels(series) -> np.ndarray:
    def one(v):
        s = str(v).strip().upper()
        if s in ("T", "ATTACK", "TRUE", "ANOMALY"):
            return 1
        if s in ("R", "NORMAL", "FALSE", "BENIGN"):
            return 0
        try:
            return int(float(s) != 0)
        except (TypeError, ValueError):
            return 0

    return np.array([one(v) for v in series], dtype=np.int64)


def _attack_from_filename(name: str) -> int:
    low = name.lower()
    for key, idx in _FILE_ATTACK.items():
        if key in low:
            return idx
    return 1  # unknown attack file -> generic attack family


def _attack_from_syncan_filename(name: str) -> int:
    low = name.lower()
    for key, idx in _SYNCAN_ATTACK.items():
        if key in low:
            return idx
    return 1  # unknown SynCAN test file -> generic attack family


def _concat(parts: list[dict]) -> dict:
    out = {
        "ts": np.concatenate([p["ts"] for p in parts]),
        "ids": np.concatenate([p["ids"] for p in parts]),
        "payload": np.concatenate([p["payload"] for p in parts], axis=0),
        "labels": np.concatenate([p["labels"] for p in parts]),
        "atype": np.concatenate([p["atype"] for p in parts]),
    }
    order = np.argsort(out["ts"], kind="mergesort")
    for k in out:
        out[k] = out[k][order]
    return out


def summarize(d: dict) -> dict:
    validate(d)
    out = {
        "frames": int(len(d["ts"])),
        "ids": int(len(np.unique(d["ids"]))),
        "attack_frac": float(np.mean(d["labels"])),
        "duration_s": float(d["ts"][-1] - d["ts"][0]) if len(d["ts"]) else 0.0,
        "per_attack": {},
    }
    for i, name in enumerate(ATTACK_TYPES):
        out["per_attack"][name] = int(np.sum(d["atype"] == i))
    return out


def _main(argv=None):
    ap = argparse.ArgumentParser(description="Inspect a real CAN dataset")
    ap.add_argument("dataset", choices=sorted(_ALIASES))
    ap.add_argument("--root", default="data/raw")
    args = ap.parse_args(argv)

    d = load(args.dataset, root=args.root)
    print(summarize(d))
    w = windows(d)
    print(f"windows={len(w['y'])} X={w['X'].shape} A={w['A'].shape} "
          f"pos={w['y'].mean():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
