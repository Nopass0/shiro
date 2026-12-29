"""Causality, warm-up and numerical limits of the eight-second demo."""

import numpy as np
import pytest

from bench.motion_coach import SCORE, SHOW, ZERO, adjust, evaluate

CONFIG = {"mode": "flat", "prior": 8.0, "gain": 0.65, "cap": 1.25}


def reference(prob, truth):
    a = np.zeros(7, "f")
    b = a.copy()
    for p, target in zip(prob[1:, :7], truth[1:, :7], strict=True):
        a += target - p
        b += p * (1 - p)
    return (0.65 * a / (8 + b)).clip(-1.25, 1.25)


def data():
    rng = np.random.default_rng(717)
    k = rng.uniform(size=(7, 2, SHOW, 9)).astype("f")
    mouse = rng.normal(size=(7, 2, SHOW, 2)).astype("f")
    y = np.concatenate([np.round(k), -mouse], axis=3)
    cut = {"keys": [0.45] * 7, "angles": [1.6, 1.1]}
    return k, mouse, y, np.arange(len(y)), cut


def test_streaming_diagonal_matches_batch():
    k, _, y, _, _ = data()
    bias = adjust(k[:, 0], y[:, 0], **CONFIG)
    for i in range(len(y)):
        np.testing.assert_allclose(bias[i, 0], reference(k[i, 0], y[i, 0]), atol=1e-6)
    for p in (0.0, 1.0):
        k.fill(p)
        y.fill(1.0 - p)
        updated = adjust(k[:, 0], y[:, 0], **CONFIG)
        assert np.isfinite(updated).all()
        assert abs(updated).max() == 1.25
    with pytest.raises(ValueError):
        adjust(k[:, 0], y[:, 0], **{**CONFIG, "mode": "unknown"})


def test_no_label_or_look_leakage_and_one_neutral_tick():
    source = data()
    base = evaluate(source, ZERO, return_arrays=True)
    correct = evaluate(source, CONFIG, return_arrays=True)
    assert np.count_nonzero(base[0] != correct[0]) > 50
    np.testing.assert_array_equal(base[1], correct[1])
    assert not correct[0][:, 0, :7].any() and not correct[1][:, 0].any()
    assert correct[0].shape == (7, SCORE, 9)
    assert not (correct[0][:, :, 0] * correct[0][:, :, 1]).any()
    assert not (correct[0][:, :, 2] * correct[0][:, :, 3]).any()
    source[2][:, 1] = 0
    source[2][:, 0, 0] = 0
    source[2][:, 0, :, 7:] = 1
    check = evaluate(source, CONFIG, return_arrays=True)
    for i in (0, 1, 3):
        np.testing.assert_array_equal(correct[i], check[i])
    source[0][0, 1, 50:] = 1
    check = evaluate(source, CONFIG, return_arrays=True)
    np.testing.assert_array_equal(check[0][:, :50], correct[0][:, :50])
    np.testing.assert_array_equal(check[0][1:], correct[0][1:])


def test_clustered_zero_has_zero_difference():
    from bench.motion_coach import paired

    r = paired(data(), ZERO)
    assert set(r) == {"yaw", "double", "triple", "idle", "keys"}
    assert all(interval == [0, 0, 0] for interval in r.values())
