"""Adversarial budget checks and causal tests using no external recordings."""

import numpy as np
import pytest

from bench import motion_brush as b
from bench import motion_pulse_cache as cache


def fake():
    z = np.zeros((1, 160), cache.DTYPE)
    c = np.zeros((*z.shape, 2), "f")
    return z, c


def test_weights_are_bound_and_cannot_supply_nonfinite_parameters():
    src = b.WEIGHTS.read_bytes()
    w = b.decode(src)
    assert src == b.encode(w)
    for d in (
        src + b"\x00",
        src[:-1],
        b"nope" + src[4:],
        src[:4] + b"\x7f\x80\0\0" + src[8:],
    ):
        with pytest.raises(ValueError):
            b.decode(d)


def test_opportunity_refuses_nonzero_keys_cold_stale_and_classified_angles():
    z, c = fake()
    c[:] = 0.001
    z["age"][0, 1:4] = [1, 2, 3]
    z["fresh"][0, 4:11] = 1 << np.arange(7)
    c[0, 11:14] = [[0.75, 0], [-0.75, 0.01], [0, 0]]
    m = b.opportunity(z, c)
    assert not m[0, :14].any()
    assert m[0, 14:].all()
    for i in range(14):
        test = np.zeros_like(m)
        test[0, i] = True
        with pytest.raises(ValueError):
            b.validate(z, c, test)


def test_signed_prefix_total_travel_and_per_step_are_independent():
    z, c = fake()
    c[0, 1:, 0] = 0.010
    all_ok = np.ones(z.shape, bool)
    mask = b.bounded(c, all_ok)
    assert mask.sum() == 3
    np.testing.assert_array_equal(np.flatnonzero(mask), [1, 2, 3])
    b.validate(z, c, mask)
    with pytest.raises(ValueError):
        b.validate(z, c, b.opportunity(z, c))
    c[0, 1::2, 0] *= -1
    m = b.bounded(c, all_ok)
    assert m.sum() == 12
    net, total = b.validate(z, c, m)
    assert net[0] < 0.011 and 0.119 < total[0] <= 0.125
    c[0, 1:] = [0.008, 0.008]
    assert not b.bounded(c, all_ok).any()
    c[0, 1] = [0.009, 0.002]
    assert b.bounded(c, all_ok).sum() == 1


def test_future_observations_cannot_change_earlier_decisions_or_another_stream():
    rng = np.random.default_rng(7588)
    z = np.zeros((2, 4, 160), cache.DTYPE)
    z["raw"] = rng.normal(size=(*z.shape, 35))
    z["camera"] = rng.normal(size=(*z.shape, 2))
    z["age"][:, 1, 1::2] = 1
    c = rng.uniform(-0.003, 0.003, (*z.shape, 2)).astype("f")
    c[z["age"] != 0] = 0
    c[:, :, 0] = 0
    values = b.decode(b.WEIGHTS.read_bytes())

    def run():
        m = b.opportunity(z, c)
        return b.decisions(z, c, values), b.features(z, c, m & (np.arange(160) < 80))

    a, x = run()
    z["raw"][0, 0, 80:] *= -3
    c[0, 0, 80:] *= 100
    z["fresh"][0, 0, 80:] = 127
    q, y = run()
    assert np.array_equal(x, y)
    for name in b.METHODS:
        assert np.array_equal(a[name][..., :80], q[name][..., :80])
        assert np.array_equal(a[name][1], q[name][1])
        assert np.array_equal(a[name][0, 1:], q[name][0, 1:])


def test_metrics_separate_attack_from_still_and_useful_small_deltas():
    z, c = fake()
    c[0, 1:6, 0] = 0.001
    y = np.zeros((*z.shape, 11), "f")
    y[0, 2, 7] = 1
    y[0, 3:6, 9] = [0.15, -0.15, 0.75]
    m = b.opportunity(z, c)
    report = b.stats(z, y, c, {"brush": m})
    saved = report["effects"]["brush"]
    assert saved["rest"] == 2 and saved["full_rest"] == 1
    assert saved["fine"] == 2 and saved["helpful_fine"] == 1
    assert saved["helpful_gain_deg"] == pytest.approx(0.001)
    assert saved["fine_l1_change"] == pytest.approx(0)


def test_internal_segments_of_random_runs_match_the_proof():
    rng = np.random.default_rng(81917)
    z = np.zeros((64, 4, 160), cache.DTYPE)
    proposals = rng.uniform(-0.009, 0.009, (*z.shape, 2)).astype("f")
    possible = rng.random(z.shape) > 0.25
    possible[..., 0] = False
    decisions = b.bounded(proposals, possible)
    assert decisions.sum() > 1_000
    b.validate(z, proposals, decisions)
    prefix = np.cumsum(
        np.where(decisions[..., None], proposals, 0).astype("d"), axis=-2
    )
    prefix = np.pad(prefix, ((0, 0), (0, 0), (1, 0), (0, 0)))
    for length in (1, 2, 3, 20, 51, 139, 159, 160):
        distance = np.abs(prefix[..., length:, :] - prefix[..., :-length, :]).sum(-1)
        assert distance.max() <= 2 * b.NET
    assert not (decisions & ~possible).any()


def test_small_correct_and_opposite_directions_have_distinct_gain():
    y = np.zeros((4, 11), "f")
    y[:, -1] = [0.15, 0.15, 0, 0.9]
    c = np.array([[0, 0.01], [0, -0.01], [0, 0.01], [0, 0.01]], "f")
    states = b.labels(y, c)
    np.testing.assert_array_equal(states[:, 5], [True, False, False, False])
    np.testing.assert_array_equal(states[:, 4], [True, False, False, True])
    np.testing.assert_array_equal(states[:, 7], [True, False, False, False])
    np.testing.assert_array_equal(states[:, 2], [False, False, True, False])
