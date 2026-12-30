"""The deadline audit must count late samples and use only earlier turns."""

import hashlib

import numpy as np
import pytest

from bench.voice_budget import ROWS, budget, ceil_quantile, interrupt, render, reset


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
