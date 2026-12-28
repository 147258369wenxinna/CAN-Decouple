import numpy as np

from metrics import (
    asr,
    balanced_ece,
    bootstrap_ci,
    cliffs_delta,
    ece,
    holm,
    paired_wilcoxon,
)


def test_ece_perfect():
    y = np.array([0, 0, 1, 1])
    prob = np.array([0.0, 0.0, 1.0, 1.0])
    assert ece(y, prob) == 0.0


def test_ece_confidently_wrong():
    y = np.array([0, 0, 0, 0])
    prob = np.array([1.0, 1.0, 1.0, 1.0])
    assert abs(ece(y, prob) - 1.0) < 1e-9


def test_balanced_ece_is_invariant_to_class_prior():
    # Same conditional distributions, different class priors.
    neg = np.array([0.05, 0.15, 0.25, 0.35])
    pos = np.array([0.55, 0.65, 0.75, 0.85])
    y_bal = np.array([0] * 4 + [1] * 4)
    p_bal = np.r_[neg, pos]
    # Duplicate the negatives: plain ECE changes, balanced ECE must not.
    y_skew = np.r_[np.zeros(16, dtype=int), np.ones(4, dtype=int)]
    p_skew = np.r_[np.tile(neg, 4), pos]
    assert abs(ece(y_bal, p_bal) - ece(y_skew, p_skew)) > 1e-3
    assert abs(balanced_ece(y_bal, p_bal) - balanced_ece(y_skew, p_skew)) < 1e-9


def test_asr_denominator_is_detected_attacks():
    y = np.array([1, 1, 1, 0])
    clean = np.array([0.9, 0.9, 0.2, 0.9])
    adv = np.array([0.1, 0.9, 0.1, 0.1])
    # Only the first two attacks were detected before the attack; one evades.
    assert asr(y, clean, adv, thr=0.5) == 0.5


def test_asr_no_detected_attacks_is_nan():
    y = np.array([1, 1])
    clean = np.array([0.1, 0.2])
    adv = np.array([0.0, 0.0])
    assert np.isnan(asr(y, clean, adv, thr=0.5))


def test_bootstrap_ci_contains_mean():
    rng = np.random.default_rng(1)
    x = rng.normal(0.5, 0.1, size=200)
    lo, hi = bootstrap_ci(x, n=2000, seed=1)
    assert lo <= x.mean() <= hi


def test_wilcoxon_identical_is_one():
    a = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    stat, p = paired_wilcoxon(a, a.copy())
    assert stat == 0.0
    assert p == 1.0


def test_cliffs_delta_extremes():
    a = np.array([3.0, 4.0, 5.0])
    b = np.array([0.0, 1.0, 2.0])
    assert cliffs_delta(a, b) == 1.0
    assert cliffs_delta(b, a) == -1.0
    assert cliffs_delta(a, a.copy()) == 0.0


def test_holm_known_example():
    p = np.array([0.01, 0.02, 0.03, 0.04])
    adj = holm(p)
    expected = np.array([0.04, 0.06, 0.06, 0.06])
    assert np.allclose(adj, expected)
