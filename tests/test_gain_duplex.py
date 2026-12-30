"""The voice command must affect a later choice, even if ASR mis-spaces it."""

import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from bench.gain_duplex import CASES, TEXT, check_wav, questions


def trial():
    return (
        {
            "frames": [
                {"ms": 140, "race": [1, 0, 0, 0, 0, 2]},
                {"ms": 240, "race": [2, 0, 0, 0, 1, 4]},
                {"ms": 290, "race": [3, 0, 0, 1, 1, 5]},
                {"ms": 340, "race": [4, 0, 0, 0, 1, 6]},
            ],
            "labels": [
                [140, "Ши́ро  ·  Сейчас бирюзовые ворота."],
                [240, "Ши́ро  ·  Хорошо, буду чередовать."],
                [340, "Ши́ро  ·  Ещё двое ворот."],
            ],
            "audio": {
                "held": [[110, True], [210, True], [310, True]],
                "active_audio_ms": [151, 251, 351],
            },
            "heard": [
                [140, TEXT[0], None, 2],
                [240, "почереди", 7, 4],
                [340, TEXT[2], None, 6],
            ],
            "length_ms": 400,
        },
        {"items": [{"text": t, "onset_ms": 100 + i * 100} for i, t in enumerate(TEXT)]},
    )


def test_verified_intent_can_be_accepted_without_a_literal_match():
    data, prompts = trial()
    answer = questions(data, prompts)
    assert sum(r["literal"] for r in answer) == 2
    assert all(r["achieved"] and r["separate_hold"] for r in answer)
    assert answer[1]["next_crossing_ms"] == 290


@pytest.mark.parametrize(
    "slot,field,new,failed",
    [(0, 3, 1, 0), (1, 4, 0, 1), (2, 3, 0, 1), (3, 0, 5, 2), (2, 0, 2, 1)],
)
def test_reject_stale_or_missing_choice(slot, field, new, failed):
    data, prompts = trial()
    data["frames"][slot]["race"][field] = new
    assert not questions(data, prompts)[failed]["achieved"]


def test_check_recorded_microphone_bytes(tmp_path):
    stream = np.arange(96, dtype="<i2")
    target = hashlib.sha256(stream.tobytes()).hexdigest()
    for broken in [False, True]:
        path = tmp_path / "session.wav"
        samples = np.full((3 * len(stream), 2), 4000, dtype="<i2")
        samples[:, 1] = stream.repeat(3)
        samples[0, 1] += int(broken)
        with wave.open(str(path), "wb") as f:
            f.setparams((2, 2, 48000, 0, "NONE", "uncompressed"))
            f.writeframes(samples.tobytes())
        if broken:
            with pytest.raises(ValueError):
                check_wav(path, target)
        else:
            check_wav(path, target)


def test_aggregate_has_four_attempts_and_a_negative_stress_case():
    root = Path(__file__).resolve().parents[1] / "reports"
    w = json.loads((root / "gain-voice-windows.json").read_bytes())
    l = json.loads((root / "gain-voice-linux.json").read_bytes())
    assert tuple(w) == CASES and len(l) == 2
    all_runs = (*w.values(), *l.values())
    assert len({r["near_sha256"] for r in all_runs}) == 1
    assert len({r["trace_sha256"] for r in all_runs}) == len(all_runs)
    assert sum(r["full_turns"] for r in w.values()) == 12
    assert sum(r["literal_count"] for r in w.values()) == 8
    assert any(r["state"] == "failure" for r in w.values())
    assert all(r["achieved_count"] == 1 for r in l.values())
