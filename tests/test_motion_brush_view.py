"""Check view projection, Java clamps, byte accounting and clock interpretation."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from bench import motion_brush_view as view


def test_pose_reconstruction_has_float_precision_and_real_clamps():
    # A clamp discards part of the first movement, the next is still effective.
    commands = np.array([[(9, 22), (-0.01, -0.00001)]], "f")
    expected = np.array([[(90, 10014), (89.99, 10014)]], "f")
    steps = view.simulate(expected, (89, 10000), commands)
    assert steps[0, 0].tolist() == [1, 14]
    assert steps[0, 1, 1] == 0 and steps[0, 1, 0] < 0
    bad = expected.copy()
    bad[0, 0, 0] = 91
    with pytest.raises(ValueError, match="arithmetic"):
        view.simulate(bad, (89, 10000), commands)


def test_projection_respects_periodicity_poles_and_vertical_field():
    origin = np.array([[0, 0], [0, 179], [90, 0]])
    changed = np.array([[45, 0], [0, -179], [90, 91]])
    angles = view.separation(origin, changed)
    assert np.allclose(np.rad2deg(angles), [45, 2, 0], atol=1e-10)
    assert view.pixels(angles[0], 720, 90) == pytest.approx(360)
    with pytest.raises(ValueError):
        view.pixels(np.pi / 2, 1080)


def test_wall_and_thread_clocks_have_paired_indices_and_cover_only_fresh_frames():
    z = np.zeros((1, 3), view.cache.DTYPE)
    z["age"][0, 1] = 1
    take = np.array([[True, False, False]])
    rows = struct.pack(">8q", 1, 0, 51_000_000, 50_000, 0, 0, 120, 210)
    report = view.probe(rows * view.REPS, z, take)
    assert report["thread_at_wall_peak_us"] == 50
    assert report["wall_over_1ms_with_under_100us_cpu"] == view.REPS
    assert report["wall"]["n"] == 2 * view.REPS
    with pytest.raises(ValueError, match="clocks"):
        view.probe(rows * view.REPS, np.zeros_like(z), take)
    with pytest.raises(ValueError, match="Nonrepeatable"):
        view.probe(rows * view.REPS, z, ~take)


def test_records_are_from_the_released_trial_and_use_dev_only():
    rec = json.loads(Path("reports/motion-brush-view.json").read_bytes())
    assert rec["cache"] == "dev" and rec["window"] == 160 and rec["schedule"] == "20"
    assert rec["source"] == view.cpu.sha(view.VIEW)
    assert rec["jar"] == view.jvm.KNOWN
    assert rec["weights"] == view.cpu.sha(view.brush.WEIGHTS)
    assert rec["vertical_fov"] == view.FOV
    assert rec["omitted"] > rec["omitted_at_rest"] > 0
    for start, row in zip(view.STARTS, rec["starts"], strict=True):
        assert row["start_pitch_yaw_deg"] == list(start)
        assert row["rest_omitted_after_rounding"] <= rec["omitted_at_rest"]
        for height, values in row["projection"].items():
            angle = np.deg2rad(row["peak_ray_difference_deg"])
            assert values["peak_center_shift_px"] == pytest.approx(
                view.pixels(angle, int(height))
            )
