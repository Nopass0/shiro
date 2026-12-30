"""RGB veto replay guards. Synthetic inputs only, no game, network or JDK."""

import json

import numpy as np
import pytest

from bench import motion_still_eval as replay
from bench import motion_still_fit as fit
from bench import motion_still_report as report


def fixture():
    grid = replay.panel(True)
    z = np.zeros((2, len(grid), replay.TICKS), replay.TRACE)
    for i, (r, mode, stop) in enumerate(grid):
        if stop:
            # No other natural duplicates in this synthetic example.
            z["age"][:, i, replay.START : replay.END] = np.arange(
                1, replay.END - replay.START + 1
            )
        if r in (1, 2):
            z["age"][:, i] = np.arange(replay.TICKS) % (2**r)
        for which in range(2):
            arm = z["arm"][:, i, :, which]
            if mode == 0 or which:
                arm["age"][:] = z["age"][:, i]
                if stop:
                    arm["age"][:, replay.START + 3 :] = -1
            arm["mask"][:, 1:] = arm["age"][:, 1:] == 0
    replay.verify(z)
    return z, grid


def test_match_frozen_protocol_and_holdout_identity():
    cfg = report.protocol()
    assert json.loads(report.LOCK.read_bytes()) == cfg
    assert len(cfg["known"]) == 6 and len(cfg["novel"]) == 4
    assert len(replay.panel(False)) == 29 and len(replay.panel(True)) == 45
    assert len(cfg["targets"]) == 6
    assert (set(fit.DEV) & set(fit.TRAIN)) == set()
    assert len({v["episode"] for v in report.prior_records()}) >= 500
    rows = [{"episode": "new", "actions_sha256": "abc", "sha256": "123"}]
    report.check_distinct(rows)
    for field in rows[0]:
        with pytest.raises(ValueError, match="overlap"):
            report.check_distinct(
                rows
                + [
                    {"episode": "other", "actions_sha256": "abc1", "sha256": "456"}
                    | {field: rows[0][field]}
                ]
            )


def test_strict_model_binary_rejects_invalid_parameters():
    weights = fit.WEIGHTS.read_bytes()
    params, threshold = fit.decode(weights)
    assert 0 < threshold < 1 and len(params[3]) in (8, 16)
    assert fit.encode(params, threshold) == weights
    for blob in (
        b"",
        weights[:-4],
        b"XXXX" + weights[4:],
        weights + b"ab",
        weights[:-4] + bytes.fromhex("7fc00000"),
        weights[:4] + b"\0" * 4 + weights[8:],
    ):
        with pytest.raises(ValueError):
            fit.decode(blob)


def test_freeze_boundaries_count_only_eligible_starts():
    z, grid = fixture()
    info = replay.evaluate(z, grid)
    assert report.assess(info)["pass_all"]
    k = grid.index((0, 1, 1))
    a = z["arm"][0, k, :, 1]
    a["age"][1:4] = [1, 2, 3]
    a["age"][4:] = -1
    a["mask"][:] = 0
    replay.verify(z)
    card = replay.evaluate(z, grid)["20_dot_stop"]
    assert card["learned"]["started"] == 1
    assert card["learned"]["cancel4"] == 1
    assert card["learned"]["live_dropped"] == replay.START - 1
    assert card["exact"]["has_motion_while_frozen"] == 2
    assert card["exact"]["motion_while_frozen"] == 2 * (replay.END - replay.START)


def test_fail_when_everything_is_accepted_or_blanked():
    z, grid = fixture()
    z["arm"][..., 1] = z["arm"][..., 0]
    replay.verify(z)
    verdict = report.assess(replay.evaluate(z, grid))
    assert not verdict["pass_all"] and not verdict["checks"]["stale_reduction"]
    z["arm"][..., 1]["age"][..., 1:4] = [1, 2, 3]
    z["arm"][..., 1]["age"][..., 4:] = -1
    z["arm"][..., 1]["mask"][:] = 0
    replay.verify(z)
    verdict = report.assess(replay.evaluate(z, grid))
    assert not verdict["pass_all"] and not verdict["checks"]["known_retained"]


@pytest.mark.parametrize(
    ("field", "tick", "value"),
    [
        ("mask", 0, 1),
        ("mask", 1, 3),
        ("mask", 1, 12),
        ("mask", 1, 32),
        ("mask", 1, 128),
        ("mask", replay.START, 1),
        ("look", replay.START + 23, 1),
        ("age", 1, 2),
        ("age", 1, -1),
        ("age", replay.END, 0),
        ("ns", 25, -1),
        ("feature", 7, -1),
        ("look", 70, np.nan),
    ],
)
def test_invalid_trace_is_never_scored(field, tick, value):
    z, grid = fixture()
    k = grid.index((0, 1, 1))
    z["arm"][0, k, tick, 1][field] = value
    with pytest.raises(ValueError):
        replay.verify(z)


def test_early_cancel_source_and_truncated_window():
    z, _grid = fixture()
    with pytest.raises(ValueError, match="shape"):
        replay.verify(z[..., :-1])
    z["age"][1, 0, 5] = 3
    with pytest.raises(ValueError, match="source"):
        replay.verify(z)


def test_first_held_results_expose_two_bar_failure():
    result = json.loads(report.FINAL.read_bytes())
    assert result["freeze_sha256"] == report.sha(report.LOCK)
    assert result["weights"] == report.protocol()["sha256"]
    assert (
        result["per_arm_ticks"]
        == result["unique_input_windows"] * len(replay.panel(True)) * replay.TICKS
    )
    assert result["assessment"] == report.assess(result["conditions"])
    assert not result["assessment"]["pass_all"]
    assert result["conditions"]["20_two_bars_stop"]["learned"]["cancel4"] == 0
    assert result["assessment"]["clean"]["excess_live_loss"] == 0
    assert result["assessment"]["known"]["learned"]["nonzero_while_frozen"] == 1
    assert result["assessment"]["novel"]["learned"]["nonzero_while_frozen"] == 790
    report.check_distinct(result["rows"])
    for r, expected in zip(result["rows"], report.targets(), strict=True):
        assert all(r[k] == v for k, v in expected.items())
