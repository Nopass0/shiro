"""Offline measurements, without consuming the sealed videos a second time."""

from __future__ import annotations

import json

import numpy as np
import pytest

from bench import motion_glance as probe
from bench import motion_glance_stream as stream


def test_replay_selection_and_check_integrity():
    assert json.loads(probe.PLAN.read_bytes()) == probe.protocol()
    assert len({q["episode"] for q in probe.episodes()}) == 4
    assert {r["episode"] for r in probe.episodes()}.isdisjoint(
        {x["episode"] for x in json.loads(probe.DEV.read_bytes())["recordings"]}
    )
    with pytest.raises(ValueError, match="Short"):
        probe.unpack(b"", 1)


def test_holding_means_one_key_throughout_and_one_on_each_side():
    labels = np.zeros((24, 11), "f")
    labels[5:12, 0] = 1
    labels[6:8, 1] = 1
    labels[8:10, 2] = 1
    labels[11, 4] = 1
    names = stream.masks(labels, np.array([5, 6, 7, 8, 14]), 5)
    assert names["hold"].tolist() == [False, True, False, False, False]
    assert names["multi"].tolist() == [True, True, True, True, False]
    assert names["idle"].tolist() == [False, False, False, False, True]


def test_angles_are_opposite_to_annotation_in_image_coordinates():
    y = np.zeros((3, 11), "f")
    y[0, -2:] = (1, 2)
    y[1, -2:] = (-3, -1)
    assert stream.angles(y, np.array([0]), 0, 2).tolist() == [[-1, 2]]


def test_recovered_on_fresh_frame_only():
    y = np.zeros((120, 11), "f")
    states = np.zeros((6, 17, 2), dtype=stream.STATE)
    states["state"] = 1
    states["state"][1, 5, 1] = 4
    pairs = np.zeros(119, dtype=stream.STATE)
    truth = np.ones((6, 3, 2))
    with pytest.raises(ValueError, match="Non-adjacent"):
        stream.summarize(y, pairs, states, truth)
    states["state"][1, 4, 1] = 2
    summary = stream.summarize(y, pairs, states, truth)
    assert summary["short"]["return"]["restored"] == 1
    states["state"][3, 7, 0] = 3
    with pytest.raises(ValueError, match="after stop"):
        stream.summarize(y, pairs, states, truth)


def test_measurements_count_refusals_and_any_turn_on_a_cut():
    z = np.zeros((3, 17), dtype=probe.RECORD)
    z["flags"][:, 6:] = 32 | 4
    z["flags"][1, 7] = 32 | 4 | 1 | 2
    a = probe.measurements(z, "change")
    assert a["trials"] == 3 and a["unsafe_trials"] == 1
    assert a["unsafe_turns"] == 1 and a["false_locks"] == 1
    assert a["exposed_observations"] == 33
    z["flags"][1, 7] = 32 | 1 | 2
    with pytest.raises(ValueError, match="without RGB"):
        probe.measurements(z, "change")


def test_regression_guards_count_an_invisible_reappearance():
    data = json.loads((probe.mod.REPO / "reports/motion-glance-dev.json").read_bytes())
    assert all(probe.loop_gates(data["summary"]).values())
    data["summary"]["out"]["once"]["return_correct"] = 0
    data["summary"]["change"]["once"]["unsafe_turns"] = 1
    result = probe.loop_gates(data["summary"])
    assert (
        not result["hard_stop"]
        and not result["out_recovery"]
        and not result["out_safe"]
    )
