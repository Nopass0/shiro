"""Ensure demonstration claims use the reply channel and wall time."""

import json
import wave

import numpy as np

from bench.beacons_report import audio


def fixture(folder):
    folder.mkdir()
    signal = np.zeros((48 * 96, 2), "<i2")
    signal[:, 1] = 12345
    signal[384:768, 0] = 1024
    with wave.open(str(folder / "session.wav"), "wb") as f:
        f.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        f.writeframes(signal.tobytes())
    (folder / "input.json").write_text(
        json.dumps({"scenario": "fake", "items": [{"onset_ms": 0, "offset_ms": 44}]})
    )
    packet = {
        "scenario": "fake",
        "summary": {"halted_ms": 63},
        "screen": [[0, 3], [50, 4]],
        "length_ms": 96,
        "columns": [
            "tick",
            "ready_ms",
            "fresh",
            "keys",
            "yaw",
            "pitch",
            "applied",
            "cycle_us",
            "last_choice_us",
            "hits",
            "mistakes",
            "jumps",
            "goal_changes",
        ],
        "motion": [
            [1, 8, True, 17, 4, 0, None, 101, 22, 0, 0, 1, 0],
            [2, 58, True, 1, 4, 0, None, 104, 23, 0, 0, 1, 0],
        ],
        "audio": {
            "callback_cost_ms": [0.05] * 12,
            "callback_late_ms": [0.0] * 12,
            "active_audio_ms": [8],
        },
        "heard": [],
    }
    return packet


def test_reply_must_overlap_despite_late_callbacks(tmp_path):
    folder = tmp_path / "sample"
    data = fixture(folder)
    result = folder / "result.json"
    result.write_text(json.dumps(data))
    verified = []
    first = audio(folder, overlaps=verified)
    assert verified == [(8, True)]
    assert first["confirmed_forward_turn"] == first["confirmed_takeoff_turn"] == 1
    data["audio"]["callback_late_ms"][1] = 26
    result.write_text(json.dumps(data))
    delayed = audio(folder)
    assert delayed["confirmed_forward_turn"] == delayed["confirmed_takeoff_turn"] == 0
