"""Math checks that do not require downloading an additional language model."""

import numpy as np
import pytest
import torch

from bench.span_calibrate import fit, sigmoid
from bench.span_transfer import align
from shira.span_confidence import GATE, Quality, indicators
from shira.span_reader import Evidence


def test_ridge_adapter_is_an_optimum_on_repeated_and_constant_columns():
    x = torch.randn(
        (40, 9), generator=torch.Generator().manual_seed(719), dtype=torch.float64
    )
    x[:, 0] = 1
    x[:, 2] = x[:, 3]
    y = 0.8 * x.flip(1) + torch.arange(9)
    a, b = align(x, y, ridge=0.8)
    error = x @ a + b - y
    assert torch.linalg.norm(error.sum(0)) < 1.0e-9
    assert torch.linalg.norm(x.T @ error + 0.8 * (a - torch.eye(9))) < 1.0e-9
    assert (
        error.square().sum() + 0.8 * (a - torch.eye(9)).square().sum()
        < (x - y).square().sum()
    )
    with pytest.raises(ValueError):
        align(x[:1], y)


def test_score_replays_with_no_article_data_in_weights(tmp_path):
    x = np.random.default_rng(44).normal(size=(128, 41)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] > 0).astype(np.float64)
    w = fit(x, y)
    assert w.shape == (42,)
    assert np.mean((sigmoid(x @ w[:-1] + w[-1]) > 0.5) == y) > 0.9
    np.savez(tmp_path / GATE, beta=w, cut=1.5)
    q = Quality(tmp_path)
    s = "Количество упаковок — 12."
    prompt = "Сколько упаковок?"
    p = Evidence(s.index("12"), len(s) - 1, 2.0, 3.0)
    row = indicators(prompt, s, p)
    assert row.shape == (41,) and np.isfinite(row).all()
    assert abs(q.score(prompt, s, p) - float(row @ w[:-1] + w[-1])) < 1e-5
    np.savez(tmp_path / GATE, beta=w, cut=float("nan"))
    with pytest.raises(ValueError):
        Quality(tmp_path)
