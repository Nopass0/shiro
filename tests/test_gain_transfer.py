"""VPT test-time calibration uses verified previous turns only."""

import hashlib
import json

import numpy as np
import pytest

from bench.gain_data import PERIODS, POINTS, measure, select
from bench.gain_flow import (
    WEIGHTS,
    Estimator,
    feature,
    geometry,
    integrate,
    predict,
    read,
)
from bench.gain_transfer import LOCK, assess, replay, schedule, stamp, summarize


def test_training_and_test_groups_are_distinct():
    s = select()
    a = {r["group"] for split in ("train", "dev") for r in s[split]}
    b = {r["group"] for r in s["test"]}
    assert len(a) == 2 and len(b) == 3 and not a & b
    assert len(s["train"]) == 2 and len(s["test"]) == 3
    assert stamp() == json.loads(LOCK.read_bytes())


def test_rotation_jacobian_and_blank_pixels():
    # A tiny known centered rotation, projected onto the flow grid.
    x = (POINTS[:, 0] - 64) / 51.0
    y = (POINTS[:, 1] - 36) / 51.0
    yaw, pitch = 0.35, -0.18
    k = np.pi / 180 * 51.0
    flow = np.c_[
        ((1 + x * x) * yaw + x * y * pitch) * k,
        ((1 + y * y) * pitch + x * y * yaw) * k,
        np.ones(len(x)),
        np.zeros(len(x)),
    ][None]
    z = geometry(flow)
    assert abs(z[0, 0] - yaw) < 0.005 and abs(z[0, 2] - pitch) < 0.005
    blank = np.zeros((60, 128), np.uint8)
    result = geometry(measure(blank, blank)[None])
    assert np.isfinite(result).all() and not result.any()


def test_model_is_small_and_rejects_wrong_abi():
    data = WEIGHTS.read_bytes()
    assert len(data) == 612
    net = read(data)
    out = predict(net, feature(np.zeros((3, 12))))
    assert out.shape == (3, 2)
    for broken in (
        data[:-1],
        b"SFG2" + data[4:],
        data[:-4] + np.array(np.nan, dtype="<f4").tobytes(),
    ):
        with pytest.raises(ValueError):
            read(broken)


def test_only_past_commands_affect_results_and_repeats_are_held():
    for p in PERIODS:
        n = 109
        cmds = np.full((n, 1), 2.0, dtype="f4")
        observations = np.zeros(((n - 1) // p, 12))
        observations[:, 4] = 25
        observations[:, 6] = 4.0 * p
        altered = cmds.copy()
        altered[53:] *= 2
        a = replay(observations, None, cmds, p, "geometry")
        b = replay(observations, None, altered, p, "geometry")
        assert (a[:54] == b[:54]).all() and a[-1, 0] > 1.9 and b[-1, 0] < 1.1
        assert np.all(np.flatnonzero(np.diff(a[:, 0])) % p == p - 1)
        assert (integrate(cmds[:, 0], p) == 2 * p).all()
        assert not (
            replay(observations, None, np.zeros_like(cmds), p, "geometry") != 1
        ).any()


def test_switch_timing_and_censoring():
    yaw = np.full(160, 1.5)
    x, g = schedule(yaw)
    assert np.allclose(x * g, yaw[:, None])
    known = assess(g, g)
    assert known["switch"]["lock_ms"] == [0, 0, 0]
    assert known["unchanged"]["lock_ms"] == []
    fixed = assess(np.ones_like(g), g)
    assert fixed["switch"]["lock_ms"] == [None, None, 0]
    assert fixed["switch"]["within15"] == 80
    assert fixed["double"]["within15"] == 0
    bad = g.copy()
    bad[40:52, 3] = 1.0
    bad[42:44, 3] = 0.5
    assert assess(bad, g)["switch"]["lock_ms"] == [600, 0, 0]


def test_one_wrong_measurement_does_not_change_gain():
    a = Estimator()
    for v in [2.0, 0.4, 2.0, 0.4, 2.0, 0.4]:
        a.update(v, 0.8)
    assert a.value() == 1.0
    for _ in range(9):
        a.update(2.0, 0.9)
    assert abs(a.value() - 2.0) < 0.001


@pytest.mark.parametrize("subset", ("test", "dev"))
def test_published_metrics_match_all_frozen_episodes(subset):
    report = json.loads(LOCK.with_name(f"gain-flow-{subset}.json").read_bytes())
    assert report["split"] == subset
    assert (
        report["stamp"]
        == hashlib.sha256(json.dumps(stamp(), sort_keys=True).encode()).hexdigest()
    )
    assert report["totals"] == summarize(report["episodes"])
    episodes = {r["episode"]: r["count"] for r in select()[subset]}
    assert report["episodes"].keys() == episodes.keys()
    for ep, n in episodes.items():
        for period in PERIODS:
            entry = report["episodes"][ep][f"{20 // period}hz"]
            assert entry["observations"] == (n - 1) // period
            assert len(entry["methods"]) == 6
            for cases in entry["methods"].values():
                for name, case in cases.items():
                    assert 0 <= case["within15"] <= case["ticks"] == n
                    assert case["over50"] + case["within15"] <= n
                    assert len(case["lock_ms"]) == (3 if name == "switch" else 0)
