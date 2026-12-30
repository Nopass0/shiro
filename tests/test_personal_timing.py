"""Synthetic checks for training boundaries and the editable one-shot adapter."""

import json
import shutil

import numpy as np
import pytest

from bench.motion_eval import load
from bench.personal_timing import (
    OFF,
    ROLES,
    SHOW,
    corrected,
    infer,
    parameters,
    select,
    solve,
    support_stats,
    tilt,
    windows,
)
from bench.personal_timing_report import (
    DEV,
    FIXED,
    assess,
    build,
    compare,
    grid,
    infer_actions,
    joint_choice,
    other_episode,
    paired_counts,
    signature,
    starts,
    values,
)
from bench.react import BASE
from bench.react_choose import realize
from bench.react_search import reference, reset

CURRENT = {"gain": 0.25, "ridge": 1.0, "pair": False, "side": 1.0, "cap": 1.25}


def fake(seed=0, n=4):
    gen = np.random.default_rng(seed)
    preds = gen.uniform(0.0, 1.0, (n, 2, SHOW, 27)).astype("f")
    preds[:, :, :, :12] /= preds[:, :, :, :12].sum(-1, keepdims=True)
    pred = preds[:, :, :, 25:]
    pred[:] = pred * 10 - 5
    labels = gen.integers(0, 2, (n, 2, SHOW, 11)).astype("f")
    return preds, labels, np.array([f"id-{i // 2}" for i in range(n)]), np.arange(n)


def test_episode_boundaries_and_unknown_teacher():
    groups = [set(select(p)) for p in ("dev", "held")]
    assert len(groups[0]) == 40 and len(groups[1]) == 54 and not groups[0] & groups[1]
    assert [
        sum(len(list(windows(v["count"]))) for v in select(p).values())
        for p in ("dev", "held")
    ] == [632, 728]
    assert list(windows(339)) == []
    assert list(windows(680)) == [(0, 180), (340, 520)]
    for ep in select("held").values():
        seen = set()
        for a, b in windows(ep["count"]):
            assert b - a == 180 and b + SHOW <= ep["count"]
            span = set(range(a, a + SHOW)) | set(range(b, b + SHOW))
            assert len(span) == 320 and not span & seen
            seen.update(span)
    with pytest.raises(ValueError):
        other_episode(np.array(["a", "a", "a", "b"]))


def test_preceding_frame_is_not_a_training_label():
    pred, target, names, _ = fake()
    before = support_stats(pred[:, 0], target[:, 0, :, :7])
    target[:, 0, 0, :] = 1.0 - target[:, 0, 0, :]
    target[:, 1] = 1.0 - target[:, 1]
    pred[:, 0, 0, 16:23] = 1.0 - pred[:, 0, 0, 16:23]
    after = support_stats(pred[:, 0], target[:, 0, :, :7])
    for a, b in zip(before, after, strict=True):
        assert np.array_equal(a, b)
    assert np.all(names[other_episode(names)] != names)


def test_no_nonfinite_or_nonbinary_updates():
    x, y, _, _ = fake()
    y[0, 0, 8, 4] = 0.7
    with pytest.raises(ValueError):
        support_stats(x[:, 0], y[:, 0, :, :7])
    y[0, 0, 8, 4] = 1.0
    x[0, 0, 0, 20] = np.nan
    with pytest.raises(ValueError):
        support_stats(x[:, 0], y[:, 0, :, :7])


def test_joint_odds_are_bounded_and_preserve_turn_ratios():
    x, labels, _, _ = fake()
    labels[:, 0, :, 0] = 1.0
    labels[:, 0, :, 4] = 0.0
    b, old = solve(support_stats(x[:, 0], labels[:, 0, :, :7]), CURRENT)
    assert (b[:, 0] > 0).all() and (b[:, 1] < 0).all() and np.max(np.abs(b)) <= 1.25
    assert old.shape == (4, 7)
    p = x[:, 1, :, :12]
    q = tilt(p, b)
    assert np.allclose(q.sum(-1), 1.0)
    assert np.allclose(q[:, :, 1] / q[:, :, 2], p[:, :, 1] / p[:, :, 2])
    assert np.allclose(
        q[:, :, 6] / q[:, :, 0], p[:, :, 6] / p[:, :, 0] * np.exp(b[:, 0, None])
    )


def test_zero_update_and_complete_saturation():
    x, y, _, _ = fake()
    x[:, 0, :, 0:12] = 0.0
    x[:, 0, :, 0] = 1.0
    y[:, 0, :] = 1.0
    stat = support_stats(x[:, 0], y[:, 0, :, :7])
    assert (solve(stat, CURRENT)[0] == 1.25).all()
    zero = solve(stat, OFF)
    assert all(not a.any() for a in zero)
    assert np.array_equal(tilt(x[:, 1, :, :12], zero[0]), x[:, 1, :, :12])


def test_spatial_first_frame_and_reset_are_isolated():
    import torch

    torch.set_num_threads(1)
    net = load(BASE)
    rng = np.random.default_rng(28)
    a = rng.normal(size=(2, SHOW, 244)).astype("f")
    result = infer(net, a, "timing")
    # Perturb a previous shot, first-frame flow and future pixels.
    a[0] = rng.normal(size=a[0].shape)
    a[1, 0, :240].reshape(24, 10)[:, 5:] += 5
    a[1, 0, 240:] += 4
    a[1, 42:] += 7
    fresh = infer(net, a, "timing")
    assert np.array_equal(result[1, :42], fresh[1, :42])
    assert not np.array_equal(result[1, 43:], fresh[1, 43:])


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs C++ compiler")
@pytest.mark.parametrize("policy", ROLES)
def test_prediction_does_not_read_query_labels(tmp_path, policy):
    data = fake()
    x, y, names, _ = data
    b = solve(support_stats(x[:, 0], y[:, 0, :, :7]), CURRENT)
    fn = build(tmp_path)
    k, a = infer_actions(fn, x[:, 1], b, policy)
    raw, old = corrected(x[:, 1], b)
    begins = starts(len(x))
    acts = reference(raw, old, begins, parameters(policy))
    expect, angle = reset(realize(old, acts), begins)
    assert np.array_equal(k.reshape(-1, 9)[:, :7], expect[:, :7])
    assert np.allclose(angle, a.reshape(-1, 2))
    assert not k[:, 0, :7].any() and not a[:, 0].any()
    counts = paired_counts(k, a, y[:, 1], names)
    assert values(counts.sum(0))["idle_rate"] >= 0
    assert all(c == [0.0, 0.0, 0.0] for c in compare(counts, counts).values())
    result = assess(fn, data, policy, CURRENT)
    assert result["windows"] == len(names)
    assert result["spec"] == CURRENT
    assert set(result["groups"]) == {
        "Timing",
        "Sides",
        "QuietLesson",
        "Personal",
        "Unrelated",
    }


def test_selected_recipe_is_fixed_and_shared():
    d = json.loads(DEV.read_bytes())
    assert d["shared"] == joint_choice(d)
    assert d["shared"]["spec"] == CURRENT
    assert all(len(d[k]["candidates"]) == len(list(grid())) == 62 for k in ROLES)
    assert signature() == json.loads(FIXED.read_bytes())


def test_reports_belong_to_frozen_controller_and_count_all_query_frames():
    import hashlib
    from pathlib import Path

    from bench.personal_timing_report import SPLIT

    held = json.loads(SPLIT.read_bytes())
    runtime = json.loads(Path("reports/motion-personal-java.json").read_bytes())
    assert (
        held["protocol"]
        == hashlib.sha256(FIXED.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    )
    assert (
        runtime["source"]
        == signature()["files"][
            "integrations/motion/src/dev/shiro/motion/Controller.java"
        ]
    )
    for policy in ROLES:
        row = held[policy]
        assert row["windows"] == 728 and row["records"] == 54 and row["spec"] == CURRENT
        for group in row["groups"].values():
            assert group["ticks"] == 728 * 160 and group["idle"][1] == 51152
        results = runtime["results"][policy]
        assert runtime["windows"] == 17 and runtime["predicted_each"] == 17 * 160
        assert results["key_mismatches"] == 0 and results["max_offset_error"] < 1.0e-4
        assert results["max_angle_gap_deg"] < 0.001
        assert results["weights"] == signature()["files"][f"models/motion/{policy}.bin"]
