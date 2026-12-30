"""Registration, rotation and safety tests for the two later overlay experiments."""

import json

import numpy as np
import pytest

from bench import motion_fleck_report as movie
from bench import motion_still_course as maps


def test_recordings_are_new_and_bound():
    approved = json.loads(movie.LOCK.read_bytes())
    assert approved == movie.spec()
    fresh = {r["episode"] for r in approved["targets"]}
    prior = {r["episode"] for r in [*movie.previous.prior_records(), *movie.old()]}
    assert len(fresh) == 5 and len(prior) >= 540 and not fresh & prior
    assert len({(r["group"], r["shard"]) for r in approved["targets"]}) == 5
    assert all(r["fold"] == "test" for r in approved["targets"])
    for n in range(3, 120):
        clip = {"count": n * movie.WINDOW + movie.WINDOW - 1}
        starts = movie.intervals(clip, min(n, movie.CAP))
        assert starts[0] == 0 and starts[-1] < n and np.all(np.diff(starts) > 0)


def test_training_and_parity():
    cfg = json.loads(movie.fit.REPORT.read_bytes())
    raw = movie.fit.WEIGHTS.read_bytes()
    assert cfg["sha256"] == movie.replay.sha(raw)
    assert len(raw) == cfg["bytes"] and cfg["parameters"] == 1985
    assert cfg["train_pairs"] == 140238 and cfg["training_samples"] == 139643
    params, threshold = movie.fit.pair.decode(raw)
    assert movie.fit.pair.encode(params, threshold) == raw
    best = cfg["results"][cfg["selected"]]
    assert best["eligible"]
    assert best["cost"] == min(x["cost"] for x in cfg["results"] if x["eligible"])
    assert best["stats"][1]["false_pass"] < cfg["earlier"][1]["false_pass"]
    assert json.loads(movie.PARITY.read_bytes())["disagreements"] == 0


def test_release_order_is_rotated_back():
    s = np.zeros((1, len(movie.PANEL), movie.WINDOW), movie.TRACE)
    for i in range(1, movie.WINDOW):
        rotation = i % 3
        s["shift"][:, :, i] = rotation
        s["arm"][:, :, i]["mask"] = np.roll([1, 2, 4], -rotation)
    z = movie.unpack(s.tobytes(), 1)
    np.testing.assert_array_equal(
        z["arm"][0, 0, 1:]["mask"], np.tile([1, 2, 4], (159, 1))
    )
    s["shift"][0, 0, 2] = 3
    with pytest.raises(ValueError):
        movie.unpack(s.tobytes(), 1)


def test_no_invalid_actor_after_unrotation():
    s = np.zeros((1, len(movie.PANEL), movie.WINDOW), movie.TRACE)
    for a in range(3):
        z = s.copy()
        z["arm"][0, 1, 3, a]["age"] = 1
        z["arm"][0, 1, 3, a]["mask"] = 16
        with pytest.raises(ValueError, match="stale"):
            movie.unpack(z.tobytes(), 1)


def test_three_actor_registration_and_course_progress():
    spec = json.loads(maps.LOCK.read_bytes())
    assert maps.lock() == spec
    assert spec["extended"] == movie.replay.sha(movie.fit.WEIGHTS.read_bytes())
    assert spec["veto"] != spec["extended"]
    assert sum(upper - lower + 1 for lower, upper in spec["maps"].values()) == 24
    cases = [
        {"overlay": "clear", "stream": "mixed", "seed": 55, "policy": actor}
        for actor in reversed(maps.POLICIES)
    ]
    assert list(maps.group_by_trial(cases)) == [("clear", "mixed", 55)]
    with pytest.raises(ValueError, match="unpaired"):
        maps.group_by_trial(cases[:-1])
    with pytest.raises(ValueError, match="unpaired"):
        maps.group_by_trial([*cases[:-1], cases[1]])
