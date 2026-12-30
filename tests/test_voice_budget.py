"""The deadline audit must count late samples and use only earlier turns."""

import hashlib
import json

import numpy as np
import pytest

from bench.voice_budget import ROWS, budget, ceil_quantile, interrupt, render, reset
from bench.voice_budget_report import FRAMES, audit
from shira.mel_emphasis import SOURCE


def trace(first, arrival):
    return {
        "samples": [6144, 15360],
        "cpu": [first, arrival],
        "cpu_end": arrival + 5,
        "wall": [first + 50, arrival + 200],
        "wall_end": arrival + 206,
    }


def test_short_reserve_causal_replay():
    one = trace(60, 400)
    data = budget([one], "cpu", 1.0)
    assert data["first_ms_p95"] == 60
    assert data["raw"]["total_deficit_ms"] == 84
    assert data["held"] == data["raw"]
    full = budget([one, one], "cpu", 1.0)
    assert full["held"]["total_deficit_ms"] == 84
    assert full["raw"]["total_deficit_ms"] == 168
    assert full["held"]["turns_with_gaps"] == 1
    wall = budget([one], "wall", 1.0)
    assert wall["raw"]["total_deficit_ms"] == 234


def test_no_scaling_of_device_duration():
    row = trace(60, 260)
    assert budget([row], "cpu", 1.0)["raw"]["total_deficit_ms"] == 0
    assert budget([row], "cpu", 2.0)["raw"]["total_deficit_ms"] == 144
    assert budget([row], "cpu", 2.0)["first_ms_p95"] == 120
    for speed in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            budget([row], "cpu", speed)
    assert ceil_quantile([8, 4, 3], 0.5) == 4
    with pytest.raises(ValueError):
        ceil_quantile([], 0.5)
    with pytest.raises(ValueError):
        budget([], "cpu", 1.0)
    with pytest.raises(ValueError):
        reset(Playback(False), "other")


class Playback:
    def __init__(self, leak):
        self.leak = leak
        self.fast_cpu = False
        self.startup = 0.42

    def stream(self, text, style, rate, expression, cancel=lambda: False):
        step = 64 if self.startup >= 0.165 or not self.fast_cpu else 24
        for k in range(3):
            if not self.leak and cancel():
                return
            self.startup = 0.19
            yield np.full(step * 256, k + 5, dtype=np.int16)


def test_recalculate_report_reject_unpaired_or_wrong_affinity():
    def record(key):
        return {
            "key": key,
            "first_sha256": "a" * 64,
            "sha256": "b" * 64,
            **trace(38, 92),
        }

    rows = [record(r[0]) for r in ROWS[:2]]
    results = {}
    for mode, frames in zip(FRAMES, (24, 40, 64), strict=True):
        results[mode] = {
            "initial_frames": frames,
            "cancel_replay_passed": 2,
            "rows": list(rows),
            "wall": budget(rows, "wall", 1.0),
            "cpu": budget(rows, "cpu", 1.0),
            "hypothetical_cpu": [
                budget(rows, "cpu", factor) for factor in (2, 3, 4, 6)
            ],
        }
    data = {
        "source": SOURCE,
        "platform": "lab",
        "threads": 1,
        "logical_cpu_limit": 1,
        "native_vector": True,
        "slow_graph": False,
        "repeat": 1,
        "prompts": 2,
        "prompt_sha256": hashlib.sha256(json.dumps(ROWS[:2]).encode()).hexdigest(),
        "cold": record(ROWS[5][0]),
        "load_ms": 10.0,
        "results": results,
    }
    report = audit(data)
    assert report["across_modes_identical"] == 2
    assert report["results"]["buffered"]["within_mode_identical"] is None
    assert report["results"]["constrained"]["wall"]["first_ms_p95"] == 88
    with pytest.raises(ValueError, match="single-processor"):
        audit({**data, "logical_cpu_limit": 2})
    results["short"]["rows"].reverse()
    with pytest.raises(ValueError, match="unpaired"):
        audit(data)
    results["short"]["rows"].reverse()
    results["short"]["wall"]["first_ms_p95"] = 8.0
    with pytest.raises(ValueError, match="inconsistent"):
        audit(data)


@pytest.mark.parametrize("policy,frames", [("short", 24), ("constrained", 64)])
def test_cancelled_prefix_and_same_size_after_restart(policy, frames):
    for leak in (True, False):
        v = Playback(leak)
        reset(v, policy)
        row = render(v, ROWS[0])
        assert row["samples"] == [frames * 256] * 3
        assert (
            row["first_sha256"]
            == hashlib.sha256(
                np.full(frames * 256, 5, dtype=np.int16).tobytes()
            ).hexdigest()
        )
        reset(v, policy)
        if leak:
            with pytest.raises(ValueError, match="after cancel"):
                interrupt(v, ROWS[0], row, policy)
        else:
            interrupt(v, ROWS[0], row, policy)
