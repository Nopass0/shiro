from __future__ import annotations

import numpy as np
import pytest

from bench import motion_pulse_cache as cache
from bench import motion_veto as model


def test_only_delay_or_skip_a_strafe_or_sprint():
    keys = np.array([[0, 37, 37, 37, 0, 0, 8, 8, 32, 32, 0, 65]], dtype="u1")
    logits = np.zeros((*keys.shape, 4), "f")
    logits[..., 3] = 6  # remove both when both are emitted
    logits[0, 2, 0] = 12  # evidence recovers
    logits[0, 6:8, 1] = 12  # no lateral
    logits[0, 8:10, 2] = 12  # no sprint
    chosen = model.choose(keys, logits, 0.15)
    model.validate(keys, chosen)
    assert chosen.tolist() == [[0, 1, 37, 37, 0, 0, 0, 0, 0, 0, 0, 65]]
    for place, bit in [(1, 0), (3, 1), (4, 1), (11, 64)]:
        bad = chosen.copy()
        bad[0, place] = bit
        with pytest.raises(ValueError):
            model.validate(keys, bad)


def test_no_future_features():
    rng = np.random.default_rng(170281)
    x = np.zeros((2, 160), dtype=cache.DTYPE)
    x["age"][:, 1::2] = 1
    x["fresh"][:, 2::2] = 37
    angle = np.zeros((*x.shape, 2), dtype="f")
    a, m = model.inputs(x, angle)
    assert m.sum() == 158
    x["fresh"][:, 90:] = 8
    x["raw"][:, 90:] = rng.normal(size=(2, 70, 35))
    angle[:, 90:] = rng.normal(size=(2, 70, 2))
    b, k = model.inputs(x, angle)
    assert np.array_equal(a[:, :90], b[:, :90])
    assert np.array_equal(m[:, :90], k[:, :90])


def test_pinned_weights_layout():
    values = [np.full(shape, v, dtype="f") for v, shape in enumerate(model.LAYOUT)]
    raw = model.encode(values)
    assert all(
        np.array_equal(a, b) for a, b in zip(values, model.decode(raw), strict=True)
    )
    for bad in [b"NONE", raw + b"X", raw[:-8], raw[:-4] + b"\x7f\x80\0\0"]:
        with pytest.raises(ValueError):
            model.decode(bad)
