"""Contract tests for the can-train-and-test loader."""

import numpy as np
import pytest

import load_real

HEADER = "timestamp,arbitration_id,data_field"
VEH = "2011-chevrolet-impala"


def write_ctt(path, rows, header=True):
    lines = [HEADER] if header else []
    for ts, can_id, data in rows:
        lines.append(f"{ts},{can_id},{data}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def load_one(tmp_path, family="attack-free", rows=None, **kwargs):
    rows = rows or [(0.0, "6CF", "00000380"), (0.1, "075", "01")]
    write_ctt(tmp_path / VEH / family / "rec.csv", rows)
    return load_real.load("ctt", root=str(tmp_path), vehicles=[VEH], **kwargs)


def test_ctt_header_and_normal_labels(tmp_path):
    d = load_one(tmp_path)
    assert load_real.validate(d) is True
    assert d["labels"].tolist() == [0, 0]
    assert d["atype"].tolist() == [0, 0]
    assert d["meta"]["vehicle"] == VEH


def test_ctt_hex_ids(tmp_path):
    d = load_one(tmp_path, rows=[(0.0, "6CF", "00"), (0.1, "075", "00")])
    assert d["ids"].tolist() == [0x6CF, 0x75]


def test_ctt_short_payload_right_padded(tmp_path):
    d = load_one(tmp_path, rows=[(0.0, "6CF", "00000380")])
    assert d["payload"].tolist() == [[0, 0, 3, 0x80, 0, 0, 0, 0]]


def test_ctt_full_payload_unchanged(tmp_path):
    d = load_one(tmp_path, rows=[(0.0, "6CF", "0102030405060708")])
    assert d["payload"].tolist() == [[1, 2, 3, 4, 5, 6, 7, 8]]


def test_ctt_odd_payload_left_padded(tmp_path):
    d = load_one(tmp_path, rows=[(0.0, "6CF", "380")])
    assert d["payload"].tolist() == [[0x03, 0x80, 0, 0, 0, 0, 0, 0]]


def test_ctt_attack_free_label_zero(tmp_path):
    d = load_one(tmp_path, family="attack-free")
    assert d["labels"].tolist() == [0, 0]


def test_ctt_rpm_attack_label_and_atype(tmp_path):
    d = load_one(tmp_path, family="rpm-attacks")
    assert d["labels"].tolist() == [1, 1]
    assert d["atype"].tolist() == [3, 3]


def test_ctt_timestamps_sorted(tmp_path):
    d = load_one(tmp_path, rows=[(2.0, "6CF", "00"), (1.0, "6CF", "00")])
    # Each recording is rebased to 0 s, then sorted ascending.
    assert d["ts"].tolist() == [0.0, 1.0]


def test_ctt_bad_hex_mentions_file_and_row(tmp_path):
    path = tmp_path / VEH / "dos-attacks" / "bad.csv"
    write_ctt(path, [(0.0, "ZZZ", "00")])
    with pytest.raises(ValueError, match="bad arbitration_id"):
        load_real.load("ctt", root=str(tmp_path), vehicles=[VEH])


def test_ctt_family_filter(tmp_path):
    write_ctt(tmp_path / VEH / "attack-free" / "n.csv", [(0.0, "6CF", "00")])
    write_ctt(tmp_path / VEH / "rpm-attacks" / "r.csv", [(0.0, "6CF", "00")])
    d = load_real.load("ctt", root=str(tmp_path), vehicles=[VEH],
                       families=["rpm"])
    assert set(d["meta"]["families"]) == {"rpm"}
    assert d["labels"].tolist() == [1]


def test_ctt_stacks_recordings_with_gap(tmp_path):
    write_ctt(tmp_path / VEH / "attack-free" / "a.csv",
              [(0.0, "6CF", "00"), (0.5, "6CF", "00")])
    write_ctt(tmp_path / VEH / "attack-free" / "b.csv",
              [(0.0, "6CF", "00"), (0.5, "6CF", "00")])
    d = load_real.load("ctt", root=str(tmp_path), vehicles=[VEH])
    # Second recording starts at 0.5 + 1.0 s gap.
    assert d["ts"][2] >= 1.4
    assert np.all(np.diff(d["ts"]) >= 0)


def test_ctt_per_vehicle_returns_dict(tmp_path):
    for veh in (VEH, "2017-subaru-forester"):
        write_ctt(tmp_path / veh / "attack-free" / "n.csv",
                  [(0.0, "6CF", "00")])
    out = load_real.load("ctt", root=str(tmp_path), per_vehicle=True)
    assert set(out) == {VEH, "2017-subaru-forester"}
    assert all(load_real.validate(d) for d in out.values())


def test_ctt_multiple_vehicles_requires_per_vehicle(tmp_path):
    for veh in (VEH, "2017-subaru-forester"):
        write_ctt(tmp_path / veh / "attack-free" / "n.csv",
                  [(0.0, "6CF", "00")])
    with pytest.raises(ValueError, match="single-vehicle"):
        load_real.load("ctt", root=str(tmp_path))
