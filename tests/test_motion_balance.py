from __future__ import annotations

import json

import numpy as np
import pytest

from bench import motion_balance as m
from bench import motion_balance_report as report
from bench import motion_drift as drift
from bench import motion_pulse_cache as cache


def fixture():
    z = np.zeros((3, cache.TICKS), dtype=cache.DTYPE)
    z["fresh"][:, 1:] = 1
    prob = np.ones((*z.shape, 7), "f")
    return z, prob


def test_zero_duplicate_and_low_rate_never_invent_controls():
    z, p = fixture()
    z[0]["age"][1::2] = 1
    z[0]["fresh"][1::2] = 0
    z[1]["fresh"][1:] = 0
    z[2]["age"][7:] = -1
    z[2]["fresh"][7:] = 0
    assert np.array_equal(m.rectify(z, p), m.filter_jump(z["fresh"]))
    z[2]["fresh"][100] = 1
    with pytest.raises(ValueError, match="fresh"):
        m.rectify(z, p)


def test_hysteresis_is_causal_and_bound_to_forward():
    z, p = fixture()
    z[0]["fresh"][17:] = 65  # W and Shift
    z[1]["fresh"][1:] = 4  # lateral only
    z[2]["fresh"][8:11] = 0
    p[0, 9:11, 5] = 0.15
    p[0, 11, 5] = 0.09
    p[0, 12:15, 5] = 0.55
    k = m.rectify(z, p)
    assert list(k[0, 6:17]) == [1, 33, 49, 49, 49, 17, 17, 17, 17, 49, 49]
    assert (k[0, 17:] == 65).all() and (k[1, 1:] == 4).all()
    assert (k[2, 8:11] == 0).all()
    assert k[2, 11] == 49
    p[1, 4, 3] = np.nan
    with pytest.raises(ValueError, match="Probability"):
        m.rectify(z, p)


def test_repeat_halts_all_arms_and_does_not_leak_future_observations():
    z, _ = fixture()
    rng = np.random.default_rng(170281)
    z["raw"][:] = rng.normal(size=z["raw"].shape)
    z["fresh"][:, 58:62] = 0
    z["age"][:, 58:62] = np.array([1, 2, 3, -1])
    z["fresh"][:, 62:] = 0
    z["age"][:, 62:] = -1
    z["raw"][:, 58:] = 0
    w = m.decode(report.WEIGHTS.read_bytes())
    before, c = report.simulate(z, w)
    z["raw"][:, 50:58] = rng.normal(size=(3, 8, 35))
    z["camera"][:, 50:58] = rng.normal(size=(3, 8, 2))
    after, d = report.simulate(z, w)
    for name, k in before.items():
        assert not k[:, 58:].any()
        assert np.array_equal(k[:, :50], after[name][:, :50])
    assert np.allclose(c[:, :50], d[:, :50])


def test_weight_and_dataset_lock():
    report.validate_episodes()
    blob = report.WEIGHTS.read_bytes()
    assert len(blob) == 43416 and m.encode(m.decode(blob)) == blob
    for bad in [
        blob[:-4],
        blob + b"more",
        b"XXXX" + blob[4:],
        blob[:-4] + b"\x7f\x80\0\0",
    ]:
        with pytest.raises(ValueError):
            m.decode(bad)
    lock = json.loads(report.FREEZE.read_bytes())
    assert lock["sha256"][str(report.WEIGHTS)] == cache.sha(blob)
    assert lock["revision"] == report.vpt_stream.REV
    assert (
        len(set(cache.TRAIN + cache.DEV + tuple(v[0] for v in report.EPISODES))) == 35
    )


def test_strict_joint_and_multiple_key_metrics():
    y = np.zeros((1, cache.TICKS, 11), "f")
    y[0, 5:8, 0] = 1
    y[0, 5:8, 4] = 1
    y[0, 5:8, -1] = 1
    k = np.zeros((1, cache.TICKS), "u1")
    k[0, 5:8] = [17, 49, 1]
    c = y[..., -2:].copy()
    v = report.metrics(report.counts(y, k, c))
    assert v["both_match"] == 1  # the second tick has an extra sprint command
    assert v["multi_matches"] == 1 and v["multi_turn_matches"] == 1
    assert v["jump_presses"] == 1 and v["sprint_presses"] == 1
    assert v["both_f1"] == pytest.approx(1 / 3)
    assert v["triple_f1"] == pytest.approx(0.8)
    assert v["exact"] == drift.scores(drift.counts(y, k, c).sum(0))["exact"]
