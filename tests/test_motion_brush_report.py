"""Freeze integrity, episode separation, and sensitivity of Brush criteria."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from bench import motion_brush as brush
from bench import motion_brush_report as rep


def test_declared_protocol_hashes_and_no_training_or_past_shards():
    protocol = rep.protocol()
    assert json.loads(json.dumps(protocol)) == json.loads(brush.FREEZE.read_bytes())
    rows = protocol["targets"]
    assert len(rows) == 6 and all(r["fold"] == "test" for r in rows)
    assert sum(r["bytes"] for r in rows) == 600710385
    exclude = {(r["group"], r["shard"]) for r in rep.prior()}
    assert exclude.isdisjoint({(r["group"], r["shard"]) for r in rows})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rep, "prior", lambda: [rows[4]])
        with pytest.raises(ValueError, match="overlap"):
            rep.targets()


def records():
    study = []
    for i in range(6):
        delta = {
            "rest": 12 + i,
            "full_rest": 5,
            "rest_deg": 0.10,
            "full_rest_deg": 0.03,
            "helpful_fine": 1,
            "helpful_gain_deg": 0.01,
            "fine_l1_change": 0.001,
            "l1_change": -0.25,
            "suppressed": 23,
            "max_omission": 0.01,
            "max_prefix": 0.02,
            "max_travel": 0.085,
            "fine": 1,
        }
        base = {
            "ticks": 3200,
            "stopped": 0,
            "fine": 100,
            "rest_tiny": 100,
            "full_rest_tiny": 86,
            "rest_tiny_deg": 2.0,
            "full_rest_tiny_deg": 1.8,
            "helpful_fine": 40,
            "helpful_gain_deg": 2.25,
        }
        effects = {k: copy.copy(delta) for k in brush.METHODS}
        effects["fixed"]["helpful_fine"] = 3
        effects["fixed"]["rest_deg"] = 0.05
        study.append({"base": base, "effects": effects})
    return study


def test_paired_sampling_and_gate_failures():
    cells = records()
    summary = rep.merge(cells)
    assert summary["effects"]["brush"]["max_prefix"] == 0.02
    assert summary["effects"]["brush"]["rest"] == 87
    assert summary["ratios"]["brush"]["rest_fraction"] == pytest.approx(87 / 600)
    lo, hi = rep.paired(cells)
    assert 0 < lo < 0.12 < hi
    data = {
        mode: {rate: copy.deepcopy(summary) for rate in rep.cache.RATES}
        for mode in rep.MODES
    }
    data["cold"]["20"]["rest_minus_useful_95"] = [lo, hi]
    for mode in rep.MODES:
        off = data[mode]["4"]
        off["base"]["stopped"] = 120
        off["effects"]["brush"]["suppressed"] = 0
    assert all(rep.criteria(data).values())
    data["cold"]["20"]["rest_minus_useful_95"][0] = 0
    data["lesson"]["5"]["effects"]["brush"]["helpful_fine"] = 25
    data["lesson"]["10"]["effects"]["brush"]["fine_l1_change"] = 0.100
    data["lesson"]["4"]["effects"]["brush"]["suppressed"] = 1
    assert {k for k, v in rep.criteria(data).items() if not v} == {
        "primary",
        "lesson_5",
        "lesson_10",
        "lesson_4",
    }


def test_unarmed_repeated_and_cancelled_frames_cannot_become_candidates():
    z = np.zeros((1, 5, 160), rep.jvm.DTYPE)
    z[:, 4, 1:4]["age"] = np.arange(1, 4)
    z[:, 4, 4:]["age"] = -1
    assert not rep.jvm.check(z).any()
    for tick in [0, 1, 5]:
        u = z.copy()
        u["before"][0, 4, tick, 1] = 0.003
        with pytest.raises(ValueError, match="Stale"):
            rep.jvm.check(u)
    z["age"][0, 4, 8] = 0
    with pytest.raises(ValueError, match="timing"):
        rep.jvm.check(z)


def test_six_fresh_recordings_match_frozen_checks_and_episode_counts():
    held = json.loads(brush.HELD.read_bytes())
    assert held["freeze"] == rep.cache.sha(
        brush.FREEZE.read_bytes().replace(b"\r\n", b"\n")
    )
    assert held["criteria"] == rep.criteria(held["rates"])
    assert len(held["criteria"]) == 11
    assert held["passed"] == all(held["criteria"].values())
    assert held["gate_disagreements"] == 0 and held["max_model_error_deg"] < 0.0002
    assert len(held["rows"]) == len(held["recordings"]) == 6
    assert (
        held["traffic_video_bytes"]
        == sum(r["bytes"] for r in held["rows"])
        == 600710385
    )
    for m in ["cold", "lesson"]:
        size = 160 if m == "cold" else 340
        ticks = sum(r["count"] // size * 160 for r in held["rows"])
        assert set(held["rates"][m]) == set(rep.cache.RATES)
        assert all(b["base"]["ticks"] == ticks for b in held["rates"][m].values())
    cold = held["rates"]["cold"]["20"]
    episodes = [r["cold20"] for r in held["recordings"]]
    for variant in ["base", "brush", "fixed"]:
        obs = cold["base"] if variant == "base" else cold["effects"][variant]
        for metric, expected in obs.items():
            reduce = max if metric.startswith("max_") else sum
            assert reduce(s[variant][metric] for s in episodes) == pytest.approx(
                expected
            )
    pairs = [{"base": s["base"], "effects": {"brush": s["brush"]}} for s in episodes]
    assert rep.paired(pairs) == cold["rest_minus_useful_95"]
