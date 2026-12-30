"""Offline contracts for the paired readout and movement forecast experiments."""

import json

import numpy as np
import pytest

from bench import motion_periphery as flow
from bench import motion_periphery_choose as choose
from bench import motion_periphery_eval as trial
from bench import motion_periphery_fit as fit


def test_freeze_and_recording_integrity():
    assert trial.protocol() == json.loads(trial.FROZEN.read_bytes())
    for name in trial.STUDIES:
        policy, weights, thresholds = trial.verify(name)
        stats = json.loads(trial.files(name)[0].read_bytes())
        assert len(stats["train"]) == 16 and len(stats["dev"]) == 4
        assert set(thresholds) == set(fit.CLASSES)
        x = np.zeros((1, 315), np.float32)
        width = choose.width(policy["model"])
        with pytest.raises(ValueError):
            fit.apply(weights[:-4], x, hidden=width)
        a, p = fit.apply(weights, x, hidden=width)
        assert np.isfinite(a).all() and np.all((p >= 0) & (p <= 1))


def test_rotated_points_recover_direction_and_reject_missing_rows():
    rng = np.random.default_rng(2704)
    d = rng.standard_normal((45, 1, 2)).astype("f")
    q = d + np.sum(d * fit.R, axis=2)[..., None] * fit.R
    np.testing.assert_allclose(fit.inverse(q), np.broadcast_to(d, q.shape), atol=1e-6)
    rows = np.zeros((45, *flow.META), dtype="f")
    rows[:, :, :2] = q
    rows[1:, :, 4] = 1
    rows[2, :, 2] = 1.6
    rows[3, :, 3] = 20.1
    rows[4, 3:, 4] = 0
    x, center, raw, ok = fit.areas(rows)
    assert ok.tolist()[:6] == [False, True, False, False, False, True]
    assert np.isfinite(x).all()
    np.testing.assert_allclose(center[ok], d[ok, 0], atol=1e-6)
    np.testing.assert_array_equal(raw[0], [0, 0])
    # An independently moving lower HUD and centre mark do not vote.
    rows[:, ~fit.KEEP, :2] = 100.0
    np.testing.assert_array_equal(fit.areas(rows)[0], x)


def test_empty_and_shifted_images():
    a = np.zeros((72, 128), np.uint8)
    assert not flow.alignment(a, a)[:, 4].any()
    rng = np.random.default_rng(180)
    a = rng.integers(0, 256, a.shape, np.uint8)
    b = np.roll(a, 1, axis=1)
    poses = flow.alignment(a, b)
    _, _, raw, ok = fit.areas(poses[None])
    assert ok[0]
    np.testing.assert_allclose(raw[0], [1.0, 0.0], atol=0.09)


def test_next_action_offset_and_group_boundaries():
    labels = np.zeros((35, 11), np.float32)
    labels[10, 0] = 1
    labels[10, 4] = 1
    labels[10, -2:] = 1, -2
    a = fit.annotation(labels)
    b = choose.forecast(a, [17, 17])
    assert not b["label"][10].any()
    assert b["label"][9].tolist() == [
        True,
        True,
        True,
        True,
        False,
        False,
        False,
        True,
        False,
        False,
    ]
    assert b["target"][9].tolist() == [2, -1] and b["multi"][9]
    assert a["multi"][10] and not a["multi"][9]
    labels[17] = 1
    b = choose.forecast(fit.annotation(labels), [17, 17])
    assert not b["slots"][16] and not b["label"][16].any()


def test_no_future_descriptors_and_no_carry_between_trials():
    rng = np.random.default_rng(2606)
    x = rng.random((541, 135), dtype=np.float32)
    lengths = trial.boundaries(len(x))
    assert lengths.tolist() == [159, 160, 160, 62]
    a = choose.resettable_history(x, lengths)
    for i in (0, 75, 158, 159, 167, 221, 368, 539):
        q = x.copy()
        q[i + 1 :] = 1e4
        b = choose.resettable_history(q, lengths)
        np.testing.assert_array_equal(a[: i + 1], b[: i + 1])
    q = x.copy()
    q[:159] = 0
    np.testing.assert_allclose(
        a[159:], choose.resettable_history(q, lengths)[159:], atol=1e-5
    )
    assert np.all(a[159, 135:180] == 0)
    np.testing.assert_allclose(a[160, 135:180], x[159, :45] / 4, atol=1e-5)


def test_do_not_credit_angle_or_keys_in_isolation():
    y = np.zeros((20, 11), dtype="f")
    y[8, :2] = [1, 0]
    y[8, 4] = 1
    y[8, -1] = 0.3
    data = fit.annotation(y)
    angle = data["target"].copy()
    key = data["label"][:, 3:].copy()
    look = data["multi"].copy()
    for case in ("both", "wrong", "no_keys", "no_turn"):
        dx = -angle if case == "wrong" else angle
        k = key if case != "no_keys" else np.zeros_like(key)
        turn = look if case != "no_turn" else np.zeros_like(look)
        z = trial.action_scores(data, dx, turn, k)
        assert z["multi_and_turn_exact"] == (case == "both")
        assert z["jump_walk_turn_exact"] == (case == "both")
    assert not trial.buttons(np.ones((1, 7), bool))[0, [0, 1, 2, 3, 5, 6]].any()
    a = trial.confmat(np.array([True]), np.array([True]))
    b = trial.confmat(np.array([True, True]), np.array([False, False]))
    joint = trial.merge([a, b])
    assert joint["f1"] == 0.5 and joint["recall"] == 0.333333
