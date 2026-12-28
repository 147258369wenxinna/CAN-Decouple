"""Contract tests for load_real.py (run with `pytest -q`)."""

import numpy as np
import pytest

import load_real


HEADER = "Timestamp,ID,DLC,DATA[0],DATA[1],DATA[2],DATA[3],DATA[4],DATA[5],DATA[6],DATA[7],Flag"


def write_carchacking(path, rows, header=True):
    lines = [HEADER] if header else []
    for ts, can_id, flag in rows:
        data = ",".join(str((i * 7 + 1) % 256) for i in range(8))
        lines.append(f"{ts},{can_id},8,{data},{flag}")
    path.write_text("\n".join(lines) + "\n")


def test_carchacking_contract(tmp_path):
    write_carchacking(
        tmp_path / "DoS_dataset.csv",
        [(1.000, "0x100", "T"), (1.001, "0x101", "R"),
         (1.002, "0x102", "T"), (1.003, "0x103", "R")],
    )
    d = load_real.load("carchacking", root=str(tmp_path))

    assert load_real.validate(d) is True
    assert len(d["ts"]) == 4
    assert d["payload"].shape == (4, 8)
    assert d["payload"].dtype == np.uint8
    assert d["ids"].tolist() == [0x100, 0x101, 0x102, 0x103]
    assert np.all(np.diff(d["ts"]) >= 0)


def test_carchacking_labels_and_atype(tmp_path):
    write_carchacking(
        tmp_path / "DoS_dataset.csv",
        [(1.0, "0x100", "T"), (1.1, "0x100", "R")],
    )
    d = load_real.load("carchacking", root=str(tmp_path))
    assert d["labels"].tolist() == [1, 0]
    # attack family comes from the file name (DoS -> 1), normal rows stay 0
    assert d["atype"].tolist() == [1, 0]


def test_carchacking_normal_file(tmp_path):
    write_carchacking(
        tmp_path / "normal_run_data.csv",
        [(1.0, "0x100", "R"), (1.1, "0x101", "R")],
    )
    d = load_real.load("carchacking", root=str(tmp_path))
    assert d["labels"].tolist() == [0, 0]
    assert d["atype"].tolist() == [0, 0]


def test_carchacking_no_header(tmp_path):
    write_carchacking(
        tmp_path / "Fuzzy_dataset.csv",
        [(1.0, "0x100", "T"), (1.1, "0x101", "T")],
        header=False,
    )
    d = load_real.load("carchacking", root=str(tmp_path))
    assert len(d["ts"]) == 2
    assert d["atype"].tolist() == [2, 2]


def test_syncan_contract(tmp_path):
    path = tmp_path / "sequence_1.csv"
    path.write_text(
        "Time,ID,Signal1,Signal2,Label,AttackType\n"
        "0.00,16,0.1,10.0,0,0\n"
        "0.01,17,0.3,11.0,1,1\n"
        "0.02,16,0.2,12.0,0,0\n"
    )
    d = load_real.load("syncan", root=str(tmp_path))
    assert load_real.validate(d) is True
    assert len(d["ts"]) == 3
    assert d["payload"].shape == (3, 8)
    assert d["labels"].tolist() == [0, 1, 0]
    assert d["atype"].tolist() == [0, 1, 0]
    # only two signals -> bytes 4..7 remain zero
    assert np.all(d["payload"][:, 4:] == 0)


def test_validate_rejects_bad_payload(tmp_path):
    write_carchacking(
        tmp_path / "DoS_dataset.csv",
        [(1.0, "0x100", "T")],
    )
    d = load_real.load("carchacking", root=str(tmp_path))
    bad = dict(d)
    bad["payload"] = bad["payload"][:, :4]
    with pytest.raises(ValueError, match="payload"):
        load_real.validate(bad)


def test_validate_rejects_unsorted_ts(tmp_path):
    write_carchacking(
        tmp_path / "DoS_dataset.csv",
        [(2.0, "0x100", "T"), (1.0, "0x100", "R")],
    )
    d = load_real.load("carchacking", root=str(tmp_path))
    d["ts"] = np.array([2.0, 1.0])
    with pytest.raises(ValueError, match="sorted"):
        load_real.validate(d)


def test_missing_dataset_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Car-Hacking"):
        load_real.load("carchacking", root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="SynCAN"):
        load_real.load("syncan", root=str(tmp_path))


def test_windows_from_loaded(tmp_path):
    rows = [(i * 0.005, f"0x{0x100 + i % 2:03x}", "R") for i in range(200)]
    write_carchacking(tmp_path / "normal_run_data.csv", rows)
    d = load_real.load("carchacking", root=str(tmp_path))
    w = load_real.windows(d)

    assert w["X"].shape[1:] == (21, 32)
    assert w["A"].shape[1:] == (21, 21)
    assert len(w["y"]) == len(w["X"]) == len(w["ts"])
    assert set(np.unique(w["y"])).issubset({0, 1})
    assert len(w["tr"]) + len(w["va"]) + len(w["te"]) == len(w["y"])


def test_list_sources_and_load_file(tmp_path):
    write_carchacking(
        tmp_path / "DoS_dataset.csv",
        [(1.0, "0x100", "T"), (1.1, "0x101", "R")],
    )
    (tmp_path / "sequence_1.csv").write_text(
        "Time,ID,Signal1,Label\n0.00,16,0.1,0\n0.01,17,0.3,1\n"
    )
    sources = load_real.list_sources(str(tmp_path))
    assert [ds for ds, _ in sources] == ["carchacking", "syncan"]

    d1 = load_real.load_file(sources[0][1])
    assert d1["meta"]["dataset"] == "carchacking"
    assert len(d1["ts"]) == 2

    d2 = load_real.load_file(sources[1][1])
    assert d2["meta"]["dataset"] == "syncan"
    assert d2["labels"].tolist() == [0, 1]


def test_to_seconds_explicit_units():
    ts = np.array([0.0, 1.0, 2.0])
    assert np.allclose(load_real.to_seconds(ts), ts)
    assert np.allclose(load_real.to_seconds(ts, "ms"), ts / 1e3)
    assert np.allclose(load_real.to_seconds(ts, "us"), ts / 1e6)


def test_summarize(tmp_path):
    write_carchacking(
        tmp_path / "RPM_dataset.csv",
        [(1.0, "0x100", "T"), (1.1, "0x101", "R"), (1.2, "0x102", "T")],
    )
    d = load_real.load("carchacking", root=str(tmp_path))
    s = load_real.summarize(d)
    assert s["frames"] == 3
    assert s["ids"] == 3
    assert s["per_attack"]["rpm"] == 2
    assert s["per_attack"]["normal"] == 1


def test_carchacking_hex_ids_and_ragged_dlc(tmp_path):
    # Real files are headerless, IDs are hex without 0x, DLC varies per row.
    lines = [
        "1478198376.389427,0316,8,05,21,68,09,21,21,00,6f,R",
        "1478198376.389636,018f,8,fe,5b,00,00,00,3c,00,00,R",
        "1478198400.905736,02b0,5,ff,7f,00,05,49,T",
    ]
    (tmp_path / "DoS_dataset.csv").write_text("\n".join(lines) + "\n")
    d = load_real.load("carchacking", root=str(tmp_path))

    assert d["ids"].tolist() == [0x316, 0x18F, 0x2B0]
    assert d["payload"][2].tolist() == [0xFF, 0x7F, 0, 0x05, 0x49, 0, 0, 0]
    assert d["labels"].tolist() == [0, 0, 1]
    assert d["atype"].tolist() == [0, 0, 1]


def test_syncan_string_ids_and_filename_family(tmp_path):
    path = tmp_path / "test_flooding.csv"
    path.write_text(
        "Label,Time,ID,Signal1_of_ID,Signal2_of_ID,Signal3_of_ID,Signal4_of_ID\n"
        "0,85508920.2332,id7,0.05,0.75,,\n"
        "1,85508924.5848,id5,0.32,0.93,,\n"
    )
    d = load_real.load("syncan", root=str(tmp_path))
    assert d["ids"].tolist() == [10007, 10005]
    assert d["labels"].tolist() == [0, 1]
    assert d["atype"].tolist() == [0, 1]  # flooding -> dos family
