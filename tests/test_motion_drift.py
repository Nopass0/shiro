"""Bounded causal camera corrections, clock handling and paired evaluation."""

import json

import numpy as np
import pytest
import torch

from bench import motion_drift as drift
from bench import motion_drift_fit as fit
from bench import motion_drift_jvm as jvm
from bench import motion_drift_report as report
from bench.motion_pulse_cache import DTYPE, TICKS, sha


def test_objective_and_gradient_match_literal_horizons():
    rng = torch.Generator().manual_seed(521107)
    err = torch.randn(
        4, TICKS, 2, generator=rng, dtype=torch.float64, requires_grad=True
    )
    mask = torch.rand(4, TICKS, generator=rng) > 0.6
    weights = fit.ABLATIONS[2]
    actual = fit.objective(err, mask, weights)
    total = 0
    for h, w in zip(fit.WIDTH, weights, strict=True):
        sums = torch.stack([err[:, s : s + h].sum(1) for s in range(TICKS - h + 1)], 1)
        total = total + w * sums.abs().mean((1, 2)) / h**0.76
    expected = (total * (1 / (0.1 + mask.float().mean(1)))).mean()
    torch.testing.assert_close(actual, expected)
    a = torch.autograd.grad(actual, err)[0]
    b = torch.autograd.grad(expected, err)[0]
    torch.testing.assert_close(a, b)


def test_projection_on_thresholds_and_all_nonmonotonic_logits():
    angles = np.asarray(
        [0, 0.001, 0.74, 0.749, 0.75, 0.7501, 0.751, 0.82, 2, 6, 9], dtype="f"
    )
    grid = np.stack(np.meshgrid(*([np.r_[-angles, angles]] * 2)), axis=-1).reshape(
        -1, 2
    )
    for cut in (0.1, 0.25, 0.5):
        for gain in (0, 0.005, 0.33, 0.75, 1):
            for keep in (False, True):
                scores = np.tile([gain, 1 - gain, float(keep), 1.0], (len(grid), 1))
                out = drift.project(grid, scores, cut)
                drift.validate(grid, out)
                expected = drift.sign(grid[:, 0]) if keep else 0
                np.testing.assert_array_equal(drift.sign(out[:, 0]), expected)
    with pytest.raises(ValueError):
        drift.validate(grid, -grid)


def test_gate_uses_current_image_and_bounded_past_only():
    rng = np.random.default_rng(61514)
    z = np.zeros((3, 1, TICKS), DTYPE)
    z["age"][:] = np.arange(TICKS) % 4
    valid = z["age"] == 0
    valid[..., 0] = False
    z["camera"][valid] = rng.uniform(-9, 9, (valid.sum(), 2))
    z["raw"][valid] = rng.normal(size=(valid.sum(), 35))
    z["fresh"][valid] = rng.choice([0, 1, 17, 42], valid.sum())
    weights = drift.decode(drift.WEIGHTS.read_bytes())
    original = drift.correct(z, weights)
    drift.validate(z["camera"], original)
    assert not original[~valid].any()
    assert np.any(original != z["camera"])
    np.testing.assert_array_equal(drift.fraction(z["age"])[..., 7:], 0.25)
    x, mask = drift.features(z)
    np.testing.assert_array_equal(x[mask][:, -1], 4)
    z[..., 89:] = 0
    np.testing.assert_array_equal(
        drift.correct(z, weights)[..., :89, :], original[..., :89, :]
    )


def test_buttons_only_support_never_peeks_into_query_or_gap():
    # Invalid JSON outside support proves that no other label is parsed.
    sample = (
        b'{"forward":1,"left":1,"attack":1,"mouse":[42,17]}\n' * TICKS
        + b"not available\n" * (TICKS + 20)
    )
    out = jvm.support(sample * 2, 2 * jvm.PAIR)
    assert out == bytes([5]) * (2 * TICKS)
    with pytest.raises(ValueError):
        jvm.support(sample, len(sample))


def test_signed_drift_does_not_cross_independent_windows():
    y = np.zeros((2, TICKS, 11), "f")
    y[0, 0, :7] = [1, 0, 0, 0, 1, 0, 0]
    y[0, 0, -1] = 0.75
    c = y[..., -2:].copy()
    k = np.zeros((2, TICKS), "u1")
    k[0, 0] = 17
    c[0, -1, 0] = 1
    c[1, 0, 0] = -1
    m = drift.summary(drift.counts(y, k, c))
    assert m["counts"]["exact"] == 2 * TICKS - 2
    assert m["counts"]["idle_false"] == 2
    assert m["scores"]["triple_f1"] == 1
    assert m["scores"]["active_exact"] == 1
    assert m["scores"]["drift_160_pitch"] == 1
    assert m["scores"]["drift_10_pitch"] == 1 / 16


def test_no_reactivation_or_late_actions_on_duplicates():
    z = np.zeros((2, 5, TICKS), dtype=jvm.RECORD)
    z[:, 4, 1:4]["age"] = np.arange(1, 4)
    z[:, 4, 4:]["age"] = -1
    jvm.check(z)
    z[:, 4, 5]["age"] = 0
    with pytest.raises(ValueError):
        jvm.check(z)
    z[:, 4, 5]["age"] = -1
    z[:, 4, 2]["camera"] = [0.1, 0.2]
    with pytest.raises(ValueError):
        jvm.check(z)


def test_frozen_corrector_and_disjoint_replays():
    raw = drift.WEIGHTS.read_bytes()
    assert drift.encode(drift.decode(raw)) == raw
    for damaged in (
        raw[:-4],
        raw + b"\0" * 4,
        b"SHD2" + raw[4:],
        raw[:4] + b"\xff" * 4 + raw[8:],
    ):
        with pytest.raises(ValueError):
            drift.decode(damaged)
    protocol = report.protocol()
    assert protocol["weights"] == sha(raw)
    assert len(protocol["targets"]) == 10
    if drift.FREEZE.is_file():
        assert protocol == json.loads(drift.FREEZE.read_bytes())
    if drift.HELD.is_file():
        result = json.loads(drift.HELD.read_bytes())
        assert result["freeze"] == report.code_hash(drift.FREEZE)
        assert result["criteria"] == report.criteria(
            result["primary"], result["support"]
        )
        assert result["passed"] == all(result["criteria"].values())
        for rec, expected in zip(result["rows"], protocol["targets"], strict=True):
            assert all(rec[k] == v for k, v in expected.items())
