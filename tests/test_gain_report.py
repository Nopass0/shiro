"""Independent checks of the lagged actuator telemetry reader."""

import copy

import pytest

from bench.gain_report import episode, paired, schedule, stable, validate


def fixture():
    rows = []
    for tick in range(64):
        moving = tick >= 2
        yaw = 1.5 if moving else 0
        passed = int(tick >= 61)
        rows.append(
            {
                "seed": 74,
                "init": 0,
                "delay": 2,
                "relative": 2.0,
                "adaptive": 0,
                "tick": tick,
                "fresh": int(tick % 4 == 0),
                "gain": 0.0,
                "score": 0.0,
                "turn": 0.0,
                "scale": 1 + int(tick >= 52),
                "estimate": 1.0,
                "shift": 52,
                "render_ns": 50,
                "sensor_ns": 50,
                "pilot_ns": 80,
                "total_ns": 195,
                "raw_yaw": yaw,
                "yaw": yaw,
                "pitch": 0.0,
                "mask": 49 if tick in (58, 59) else 33 if moving else 0,
                "goal": int(tick > 61),
                "done": passed,
                "jumps": int(tick >= 58),
                "bars": passed,
                "faults": 0,
                "gusts": int(tick >= 55),
                "knocks": 0,
                "aim_error": 1.0,
                "actual_yaw": yaw * (1 + int(tick >= 52)),
                "residual": yaw * int(tick >= 52),
                "state": "Running" if tick < 63 else "Edge",
            }
        )
    return rows


def test_key_repeat_is_one_takeoff_and_gust_crossing_checks_physics():
    rows = fixture()
    result = episode(rows)
    assert result["run_turn_jump_command"] == 2 and result["run_turn_takeoff"] == 1
    assert result["locked"] is None and result["passed_in_600ms"] == [6]
    for r in rows[59:]:
        r["faults"] = 1
    assert not episode(rows)["passed_in_600ms"]
    assert stable([0, 1, 1, 0, 1, 1, 1], 1, predicate=bool) == 3
    assert stable([1, 1, 0, 1, 1], 0, predicate=bool) is None


@pytest.mark.parametrize(
    ("tick", "key", "bad", "message"),
    [
        (0, "mask", 33, "startup"),
        (4, "fresh", 0, "stale"),
        (15, "goal", 1, "order"),
        (56, "scale", 3, "gain"),
        (63, "state", "Running", "incomplete"),
        (21, "turn", 1.5, "future action"),
        (23, "done", 2, "invalid"),
        (17, "estimate", 1.05, "baseline"),
    ],
)
def test_tampered_telemetry(tick, key, bad, message):
    rows = fixture()
    rows[tick][key] = bad
    with pytest.raises(ValueError, match=message):
        validate(rows)


def test_paired_outcomes_are_resampled_by_route():
    records = {k: {"clean": int(k[0] == 100 and k[4] == 1)} for k in schedule(100, 2)}
    saved = copy.deepcopy(records)
    out = paired(records)
    assert out["tracks"] == 2 and out["trials"] == 24
    assert out["delta_pp"] == 50 and out["gained"] == 12 and out["same"] == 12
    assert out["paired_ci95_pp"] == [0.0, 100.0]
    assert saved == records


def test_shared_client_uses_the_frozen_sensor_and_benchmark():
    """Recreate the three pre-move source files and verify their original hashes."""
    import hashlib
    import json

    from bench.gain_report import LOCK, ROOT, signature

    stamp = signature()
    assert stamp == json.loads(LOCK.read_bytes())
    previous = json.loads((ROOT / "reports/gain-freeze.json").read_bytes())
    optical = "src/voxel/optical.rs"
    old = "bench/gain_sensor.rs"
    latest = stamp["sources"]
    del latest[optical]
    for name, text in (
        (old, (ROOT / optical).read_text().replace("use super::", "use crate::", 2)),
        (
            "bench/gain.rs",
            (ROOT / "bench/gain.rs")
            .read_text()
            .replace('#[path = "../src/voxel/optical.rs"]\n', ""),
        ),
        (
            "bench/gain_report.py",
            (ROOT / "bench/gain_report.py")
            .read_text()
            .replace(optical, old)
            .replace("gain-shared-freeze.json", "gain-freeze.json"),
        ),
    ):
        latest[name] = hashlib.sha256(text.encode()).hexdigest()
    assert previous == stamp
