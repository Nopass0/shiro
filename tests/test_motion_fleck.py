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


def test_independent_maps_keep_failures_and_limits_visible():
    report = json.loads(maps.FINAL.read_bytes())
    assert report.pop("freeze_sha256") == movie.sha(maps.LOCK)
    assert sum(r["rows"] for r in report.values()) == 2520
    assert {
        (group, check)
        for group, r in report.items()
        for check, ok in r["checks"].items()
        if not ok
    } == {("ordinary", "mixed_progress"), ("perspective", "clear")}

    def total(mode, arm, metric):
        return sum(r["perturbed"][mode][arm][metric] for r in report.values())

    assert total("frozen", "fleck", "cancel4") == 96
    assert total("frozen", "fleck", "movement_from_onset") == 0
    assert total("frozen", "exact", "held_motion") == 960
    assert [
        total(rate, "fleck", "finishes") for rate in ("20", "10", "5", "mixed")
    ] == [96, 66, 0, 80]
    for rate in ("10", "5", "mixed"):
        assert total(rate, "fleck", "held_motion") == 0 < total(rate, "fleck", "held")
    for g in report.values():
        for event in ("mouse", "focus"):
            assert all(
                t["movement_from_onset"] == 0 for t in g["perturbed"][event].values()
            )


def test_media_bound_to_map_run_and_actual_trace_lengths():
    p = maps.FINAL.with_name("motion-fleck-media.json")
    report = json.loads(p.read_bytes())
    assert report["source"] == movie.sha(maps.FINAL)
    assert len(report["rows"]) == 12
    assert all(len(m["sha256"]) == 64 for m in report["rows"])
    groups = maps.group_by_trial([m["row"] for m in report["rows"]])
    assert len(groups) == 4
    nframes = 0
    for (overlay, _, seed), group in groups.items():
        assert (overlay, int(seed)) == ("together", 71505)
        nframes += max(int(row["ticks"]) for row in group) + 40
    assert int(report["video"]["nb_read_frames"]) == nframes == 623
    assert float(report["video"]["duration"]) == nframes / 20
    assert len(report["media"]) == 4
    assert set(report["shots"]) < set(report["media"])


def test_recordings_confirm_recent_failure_types_remain_in_suite():
    report = json.loads(movie.FINAL.read_bytes())
    assert report["lock"] == movie.sha(movie.LOCK)
    rows = report["rows"]
    assert [r["episode"] for r in rows] == [r["episode"] for r in movie.targets()]
    movie.previous.check_distinct([*movie.old(), *rows])
    assert sum(len(r["segments"]) for r in rows) == report["windows"] == 29
    assert (
        report["per_arm_ticks"] == report["windows"] * len(movie.PANEL) * movie.WINDOW
    )
    acceptance = movie.acceptance(report["assessment"], report["clean_imitations"])
    assert acceptance == report["acceptance"]
    assert acceptance["pass"] and acceptance["nonzero_stale"] == [62060, 6247, 17]
    assert all(
        entry["fleck"]["changed_vs_exact"] == 0
        for entry in report["clean_imitations"].values()
    )
    held_failures = {
        name: test["fleck"]["held_any_nonzero"]
        for name, test in report["conditions"].items()
        if test["fleck"].get("held_any_nonzero")
    }
    assert held_failures == {"10_quantization": 2, "10_two_bars": 10, "10_offsets": 5}
    for group in ("known", "novel"):
        guard = report["assessment"]["fleck"][group]["learned"]
        assert guard["cancel4"] == guard["started"] > 0
        assert guard["nonzero_while_frozen"] == 0
        assert guard["cancelled"] > 0 and guard["live_dropped"] > 0
