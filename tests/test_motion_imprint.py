"""Offline causality, assignment, motion and audit checks for side calibration."""

from __future__ import annotations

import json

import numpy as np
import pytest

from bench import motion_imprint as net
from bench import motion_imprint_fit as fit
from bench import motion_imprint_pairs as pairs
from bench import motion_imprint_report as report


def selected():
    return json.loads(net.PARAMETERS.read_bytes())["selected"]


def test_freeze_and_separate_episodes():
    assert report.protocol() == json.loads(report.LOCK.read_bytes())
    catalog = pairs.known()
    assert [len(catalog[k]) for k in ("train", "dev")] == [16, 4]
    assert len({r["episode"] for v in catalog.values() for r in v}) == 20
    assert len({r[0] for r in report.TEST}) == 8
    case = report.TEST[0]
    row = dict(zip(("episode", "shard", "offset", "start", "bytes"), case, strict=True))
    report.check({**row, "fold": "test"}, case)
    with pytest.raises(ValueError):
        report.check({**row, "fold": "train"}, case)


def test_support_transfer_excludes_gap_camera_and_continuations():
    y = np.zeros((pairs.N * 2 + 17, 11), np.float32)
    y[: pairs.T, 3] = 1
    y[pairs.N : pairs.N + pairs.T, 0] = 1
    y[pairs.N + pairs.T - 1, 5] = 1
    support, before = pairs.support(y)
    expected = np.frombuffer(support, "u1").reshape(-1, pairs.T)
    assert np.all(expected[0] == 8) and np.all(expected[1, :-1] == 1)
    assert expected[-1, -1] == 33
    y[:, 7:] = 1
    for i in (0, pairs.N):
        y[i + pairs.T : i + pairs.N, :7] = 1
    same, after = pairs.support(y)
    assert same == support
    assert not before.any() and after.all()
    with pytest.raises(ValueError):
        pairs.support(y[: pairs.N - 1])


def test_telemetry_drops_and_stale_decisions():
    z = np.zeros((2, 11, pairs.T), pairs.PACKED)
    z[:, 9:, 4:]["age"] = -1
    pairs.validate(z)
    z[0, 9, 5]["keys"] = 4
    with pytest.raises(ValueError):
        pairs.validate(z)
    z[0, 9, 5]["keys"] = 0
    z[0, 2, 7]["age"] = 1
    with pytest.raises(ValueError):
        pairs.validate(z)


def test_onset_does_not_interrupt_held_turn_or_touch_stale_decisions():
    z = np.zeros((5, 16), pairs.PACKED)
    z[:, 6:]["keys"] = 5
    z[1, 5]["age"] = 1
    z[2, 7]["angle"] = [0, -1]
    z[3, 6:]["keys"] = 69
    z[4, 8:]["keys"] = 9
    z["guard"] = z["keys"]
    want = np.ones(z.shape, bool)
    want[0, 8] = False
    want[4, 6] = False
    after = net.protected(z, want, "onset")
    net.verify(z["guard"], after)
    np.testing.assert_array_equal(after[0, 6:], [1, 1] + [5] * 8)
    np.testing.assert_array_equal(after[1, 6:], [5] * 10)
    np.testing.assert_array_equal(after[2, 6:], [1] + [5] * 9)
    np.testing.assert_array_equal(after[3, 6:], [69] * 10)
    np.testing.assert_array_equal(after[4, 6:], [5] * 2 + [1] * 8)
    with pytest.raises(ValueError):
        net.verify(after, z["guard"])
    with pytest.raises(ValueError):
        net.verify(z["guard"], z["guard"] ^ 32)


def test_all_action_masks_and_prefix_invariance():
    rnd = np.random.default_rng(724)
    z = np.zeros((96, 160), pairs.PACKED)
    z["raw"] = rnd.standard_normal((*z.shape, 20))
    z["angle"] = rnd.standard_normal((*z.shape, 2))
    z["keys"] = rnd.integers(0, 128, z.shape)
    z["guard"] = z["keys"]
    m = net.demo(z, np.copy(z["keys"]))
    corrected = net.change(z, m, selected())
    net.verify(z["guard"], corrected)
    assert np.all(net.starts(corrected).sum(1) <= net.starts(z["guard"]).sum(1))
    for k in (1, 2, 31, 143):
        np.testing.assert_array_equal(
            net.change(z[:, :k], m, selected()), corrected[:, :k]
        )


def test_motion_reflection_and_placebo():
    rng = np.random.default_rng(75)
    obs = np.zeros((7, 160), pairs.PACKED)
    obs["raw"] = rng.standard_normal((*obs.shape, 20))
    obs["angle"] = rng.standard_normal((*obs.shape, 2))
    obs["keys"] = np.where(rng.random(obs.shape) < 0.5, 5, 9)
    obs["guard"] = obs["keys"]

    def swap(keys):
        return (keys & 115) | ((keys & 4) << 1) | ((keys & 8) >> 1)

    rev = obs.copy()
    rev["angle"][:, :, 1] *= -1
    rev["raw"][:, :, [2, 3, 9, 10]] = obs["raw"][:, :, [3, 2, 10, 9]]
    rev["raw"][:, :, 15] *= -1
    rev["keys"] = swap(obs["keys"])
    rev["guard"] = rev["keys"]
    u = net.demo(obs, obs["keys"])
    v = net.demo(rev, rev["keys"])
    np.testing.assert_allclose(u, v, atol=1e-8)
    np.testing.assert_allclose(
        net.predict(obs, u, selected()), net.predict(rev, v, selected()), atol=1e-8
    )
    np.testing.assert_array_equal(
        swap(net.change(obs, u, selected())), net.change(rev, v, selected())
    )
    ids = np.array([1, 1, 1, 2, 2, 3, 3])
    perm = net.different(ids)
    assert np.all(ids != ids[perm])
    assert sorted(perm) == list(range(len(ids)))
    with pytest.raises(ValueError):
        net.different(np.array([1, 1, 2]))


def test_exact_metric_distinguishes_two_axes_and_camera_dead_zone():
    y = np.zeros((1, 5, 11), np.float32)
    y[0, :3, 0] = 1
    y[0, 1, 4] = 1
    y[0, 0, -1] = 0.75
    y[0, 1, -2] = -0.75
    y[0, 2, -1] = 0.74999
    k = np.array([[1, 17, 1, 0, 5]], np.uint8)
    angle = np.zeros((1, 5, 2))
    angle[0, :3] = [[1, 1], [-1, 0], [0, -0.73]]
    vals = net.totals(net.counts(y, k, angle))
    assert (vals["keys"], vals["full"], vals["idle_command"]) == (4, 3, 1)
    assert (vals["compound_exact"], vals["joint_exact"], vals["jump_exact"]) == (
        1,
        1,
        1,
    )


def test_cluster_resampling_is_deterministic_and_rejects_flat_transfers():
    ids = np.array([0, 0, 1, 2, 2])
    k = np.ones((5, 3), np.uint8)
    y = np.zeros((5, 3, 11), np.float32)
    a = np.zeros((5, 3, 2))
    baseline = net.counts(y, k, a)
    advance = net.counts(y, k * 0, a)
    per = report.contrast(ids, advance, baseline)
    assert per == report.contrast(ids, advance, baseline)
    assert per["full"]["interval_pp"] == [100.0, 100.0]
    assert per["full"]["episode_deltas"] == [6, 3, 6]
    assert per["joint_exact"]["interval_pp"] is None
    assert not fit.useful({"full": 0})


def test_independent_results_keep_failed_gate_and_weak_camera_outcomes_visible():
    from bench import motion_rhythm as rhythm

    raw = json.loads(report.REPORT.read_bytes())
    assert raw["lock"] == pairs.sha(report.LOCK)
    assert not raw["promote"] and not raw["gates"]["personalization"]
    assert len(raw["episodes"]) == 8 and sum(raw["pairs_per_recording"]) == 129
    for row, case in zip(raw["episodes"], report.TEST, strict=True):
        report.check(row, case)
    assert raw["summary"]["20"]["delta"]["full"] == 47
    assert (
        raw["summary"]["20"]["other"]["full"] == raw["summary"]["20"]["adapted"]["full"]
    )
    for r in ("10", "5", "mixed", "4"):
        assert raw["summary"][r]["delta"]["removed"] == 0
    assert raw["summary"]["4"]["adapted"]["joint_exact"] == 0
    secondary = json.loads(rhythm.REPORT.read_bytes())
    assert secondary["source"] == pairs.sha(report.REPORT)
    assert secondary["lock"] == pairs.sha(rhythm.LOCK)
    assert secondary["candidate"] and secondary["full"]["walked"] == 7365
    no_show = np.zeros((3, 160), np.uint8)
    np.testing.assert_allclose(rhythm.infer(no_show, 0.34), 0.34)
    no_show[2] = 33
    assert rhythm.infer(no_show, 0.34)[2] > 0.9
