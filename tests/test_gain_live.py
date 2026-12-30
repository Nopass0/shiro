"""Exercise the complete-clock summary independently of ASR and GUI."""

import pytest

from bench.gain_live import NAMES, validate


def sample():
    return {
        "moves": [[float(k % 3 == 0), 0.2, 0.5, 50.0] for k in range(96)],
        "optics": {
            "mode": "half",
            "adapt": True,
            "delay_ms": 100,
            "columns": NAMES,
            "run_turn_takeoff": 1,
            "rows": [
                [
                    k + 1,
                    0.5 if k >= 60 else 1,
                    0.5 if k >= 70 else 1,
                    int(k >= 56),
                    int(k >= 28) + int(k >= 55),
                    int(k >= 53),
                    49 if k == 53 else 33,
                    1.5,
                    0.4,
                    0,
                    0,
                    0,
                ]
                for k in range(96)
            ],
        },
        "heard": [[2510, "по очереди", 7, 50]],
        "frames": [{"state": "running"}],
        "max_ui_gap_ms": 36,
        "last": [2, 1, 0, 1],
    }


def test_summary_uses_physics_updates_for_commands_and_takeoff():
    r = validate(sample())
    assert r["new_goal_indices"] == [56]
    assert r["onset_index"] == 60 and r["lock_ms"] == 500 and r["fresh"] == 32
    assert r["simultaneous_takeoff_indices"] == [53]
    assert r["gates"] == 2 and r["jumps"] == 1


@pytest.mark.parametrize(
    "i,col,val",
    [(23, 0, 99), (44, 1, 2), (55, 3, 1), (53, 6, 1), (76, 7, 15), (75, 11, 2)],
)
def test_reject_unordered_or_inconsistent_inputs(i, col, val):
    r = sample()
    r["optics"]["rows"][i][col] = val
    with pytest.raises(ValueError):
        validate(r)
