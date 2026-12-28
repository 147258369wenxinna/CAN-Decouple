"""Tests for exp_real.py domain construction and aggregation (no training)."""

import numpy as np
import pytest

import exp_real
from can_synth import N_NODES, OTHER_ID


def toy(n=800, seed=0, attack_from=0.6):
    rng = np.random.default_rng(seed)
    ts = np.arange(n) * 0.001
    ids = rng.integers(0, 10, n).astype(np.int32)
    payload = rng.integers(0, 256, (n, 8), dtype=np.uint8)
    labels = np.zeros(n, dtype=np.int64)
    labels[int(n * attack_from):] = 1
    return {
        "ts": ts, "ids": ids, "payload": payload,
        "labels": labels, "atype": labels.copy(),
    }


# --------------------------------------------------------------------------- #
# ID remapping
# --------------------------------------------------------------------------- #
def test_remap_ids_keeps_vocab_and_folds_rest():
    d = toy(n=20)
    d["ids"] = np.array([5, 7, 9, 5, 7, 123] * 3 + [5, 7], dtype=np.int32)
    vocab = {5: 0, 7: 1, 9: 2}
    out = exp_real.remap_ids(d, vocab)

    assert out["ids"].dtype == np.int32
    assert out["ids"].max() < N_NODES
    assert out["ids"][0] == 0 and out["ids"][1] == 1 and out["ids"][2] == 2
    assert out["ids"][5] == OTHER_ID  # 123 is outside the vocabulary
    # original contract is untouched
    assert d["ids"][0] == 5


def test_build_id_vocab_ignores_attack_injected_ids():
    normal = toy(n=200, attack_from=1.0)
    normal["ids"][:] = np.array([1, 2, 3, 4], dtype=np.int32).repeat(50)
    attack = toy(n=200, attack_from=0.5)
    attack["ids"][:] = np.array([1, 2, 3, 4], dtype=np.int32).repeat(50)
    attack["ids"][100:] = 999  # e.g. a fuzzy attack flooding a random ID
    domains = [{"d": normal}, {"d": attack}]

    vocab = exp_real.build_id_vocab(domains, n_ids=4)
    assert set(vocab) == {1, 2, 3, 4}
    assert 999 not in vocab


# --------------------------------------------------------------------------- #
# Leave-one-attack-family-out domains
# --------------------------------------------------------------------------- #
def test_split_attack_domains_disjoint_normal_blocks():
    n = 300
    d = toy(n=n, attack_from=1.0)
    d["atype"][:] = 0
    d["atype"][20:40] = 1
    d["atype"][150:170] = 2
    d["labels"] = (d["atype"] > 0).astype(np.int64)

    domains = exp_real.split_attack_domains("toy", d, stamp="s")
    assert [x["name"] for x in domains] == [
        "toy:attack-dos", "toy:attack-fuzzy",
    ]

    normal_ts = d["ts"][d["atype"] == 0]
    seen = []
    for dom, fam in zip(domains, (1, 2)):
        sub = dom["d"]
        assert np.all(np.diff(sub["ts"]) >= 0)
        assert set(np.unique(sub["atype"])) <= {0, fam}
        assert np.all(sub["atype"][sub["atype"] > 0] == fam)
        seen.append(sub["ts"][sub["atype"] == 0])

    # normal traffic is partitioned, never shared between domains
    union = np.sort(np.concatenate(seen))
    assert np.array_equal(union, normal_ts)
    assert len(np.intersect1d(seen[0], seen[1])) == 0


# --------------------------------------------------------------------------- #
# Windowing and usability
# --------------------------------------------------------------------------- #
def test_domain_windows_caps_and_splits():
    d = toy(n=1200)
    w = exp_real.domain_windows(d, max_windows=40, win=0.05, stride=0.02)

    assert w["X"].shape == (40, 21, 32)
    assert w["A"].shape == (40, 21, 21)
    assert len(w["y"]) == 40
    assert set(np.unique(w["y"])) <= {0, 1}
    assert len(w["tr"]) + len(w["va"]) + len(w["te"]) == 40
    assert np.all(np.diff(w["ts"]) > 0)


def test_usability_flags_single_class_domains():
    d = toy(n=800, attack_from=1.0)  # all normal
    w = exp_real.domain_windows(d, max_windows=200, win=0.05, stride=0.02)
    info = exp_real.usability(w, min_pos=5)
    assert info["can_source"] is False
    assert info["can_target"] is False

    d2 = toy(n=800, attack_from=0.5)
    w2 = exp_real.domain_windows(d2, max_windows=200, win=0.05, stride=0.02)
    assert exp_real.usability(w2, min_pos=5)["can_source"] is True


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def test_agg_ignores_nan_and_none():
    a = exp_real.agg([1.0, float("nan"), 3.0, None])
    assert a["n"] == 2
    assert a["mean"] == pytest.approx(2.0)
    assert a["std"] == pytest.approx(1.0)
    assert exp_real.agg([float("nan")]) == {"mean": None, "std": None, "n": 0}


# --------------------------------------------------------------------------- #
# Domain discovery from disk
# --------------------------------------------------------------------------- #
HEADER = "Timestamp,ID,DLC,DATA[0],DATA[1],DATA[2],DATA[3],DATA[4],DATA[5],DATA[6],DATA[7],Flag"


def write_carchacking(path, flag="R", n=20):
    lines = [HEADER]
    for i in range(n):
        data = ",".join(str((i * 7 + j) % 256) for j in range(8))
        lines.append(f"{i * 0.01},{0x100 + i % 3},8,{data},{flag}")
    path.write_text("\n".join(lines) + "\n")


def test_make_domains_auto_and_dataset_mode(tmp_path):
    write_carchacking(tmp_path / "DoS_dataset.csv", flag="T")
    write_carchacking(tmp_path / "Fuzzy_dataset.csv", flag="T")

    auto = exp_real.make_domains(str(tmp_path), "auto", "s")
    assert [d["name"] for d in auto] == [
        "carchacking:DoS_dataset", "carchacking:Fuzzy_dataset",
    ]
    assert all(d["dataset"] == "carchacking" for d in auto)

    merged = exp_real.make_domains(str(tmp_path), "dataset", "s")
    assert len(merged) == 1
    # recordings are stacked, not interleaved: the merged span exceeds one file
    assert merged[0]["d"]["ts"].max() > auto[0]["d"]["ts"].max()
    assert np.all(np.diff(merged[0]["d"]["ts"]) >= 0)


def test_make_domains_empty_raises(tmp_path):
    with pytest.raises(SystemExit, match="no CAN CSV"):
        exp_real.make_domains(str(tmp_path), "auto", "s")
