"""Tests for the per-vehicle ID vocabulary and window cap used by CT&T."""

import numpy as np

from features import apply_id_vocab, build_windows, id_vocab


def test_id_vocab_excludes_attack_ids_and_ranks_by_frequency():
    ids = np.array([1, 1, 1, 2, 2, 3, 9, 9, 9, 9])
    labels = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    vocab = id_vocab(ids, labels, n_ids=2)
    assert vocab == {1: 0, 2: 1}


def test_apply_id_vocab_sends_unknown_to_other_node():
    ids = np.array([1, 2, 3, 9])
    mapped = apply_id_vocab(ids, {1: 0, 2: 1}, n_ids=2)
    assert mapped.tolist() == [0, 1, 2, 2]


def test_build_windows_max_windows_caps_before_feature_work():
    n = 2000
    ts = np.arange(n) * 0.01
    ids = np.zeros(n, dtype=np.int32)
    pay = np.zeros((n, 8), dtype=np.uint8)
    labels = np.zeros(n, dtype=np.int32)
    X, A, y, at, tw = build_windows(ts, ids, pay, labels, n_ids=4,
                                    max_windows=7)
    assert len(y) <= 7
    assert X.shape[1:] == (5, 32)
    assert A.shape[1:] == (5, 5)
