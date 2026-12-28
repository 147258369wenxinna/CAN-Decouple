"""Tests for logit-margin scoring and post-hoc temperature scaling."""

import numpy as np
import torch

from train import calibrated_prob, fit_temperature, predict_logits


def test_fit_temperature_cools_overconfident_logits():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(100), np.ones(100)]
    # Heavy overlap: the raw margins are over-confident, so T should cool them.
    logits = np.r_[rng.normal(-1.0, 3.0, 100), rng.normal(1.0, 3.0, 100)]
    t = fit_temperature(logits, y)
    assert t > 1.0
    p = calibrated_prob(logits, t)
    assert np.isfinite(p).all()
    assert 0.0 < p.min() and p.max() < 1.0


class _FixedLogits(torch.nn.Module):
    def forward(self, X, A):
        return torch.tensor([[0.0, 30.0], [0.0, 50.0],
                             [0.0, 80.0], [0.0, 100.0]]), None


def test_predict_logits_keeps_ranking_when_softmax_saturates():
    model = _FixedLogits()
    X = torch.zeros(4, 5, 32)
    A = torch.eye(5).repeat(4, 1, 1)
    p = torch.softmax(torch.tensor([[0.0, 30.0], [0.0, 50.0],
                                    [0.0, 80.0], [0.0, 100.0]]), -1)[:, 1]
    assert len(torch.unique(p)) == 1          # float32 has saturated
    logits = predict_logits(model, X, A)
    assert np.all(np.diff(logits) > 0)        # margin still ranks
