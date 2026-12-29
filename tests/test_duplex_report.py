"""Audit the public fixture replay and ensure missed turns are visible."""

import wave

import numpy as np
import pytest

from bench.duplex_report import brief, clips, pcm


def turn(i):
    return {
        "id": None if i < 0 else f"{i:02d}",
        "expected": "стой" if i < 3 else "да",
        "clip": "out-8-01.wav",
        "device_ms": 8,
        "held": i >= 0,
        "near_ms": 800,
        "onset_ms": 50,
        "first_ms": 91,
        "quiet_output_ms": 90,
        "word_after_onset_ms": 380,
        "starved_callbacks": 0,
        "rendered_callbacks": 340,
        "stop_after_onset_ms": 380,
        "recognized": "стой" if i < 3 else "да",
    }


def test_never_count_an_early_cut_as_fast_interrupt():
    rows = [turn(i) for i in range(-1, 10)]
    rows[3]["quiet_output_ms"] = -240
    rows[4].update(
        recognized=None, held=False, quiet_output_ms=None, starved_callbacks=2
    )
    rows[5].update(quiet_output_ms=140)
    out = brief(rows)
    assert out["correct_words"] == 9 and out["early_holds"] == 1
    assert out["held_after_start"] == 8
    assert out["quiet_median_ms"] == 90 and out["quiet_max_ms"] == 140
    assert out["empty_callbacks"] == 2
    for bad in [[], rows[1:], rows[::-1]]:
        with pytest.raises(ValueError):
            brief(bad)


def test_pcm_clock_and_strict_timing(tmp_path):
    row = turn(1)
    folder = tmp_path / "callbacks"
    folder.mkdir()
    path = folder / row["clip"]
    arr = np.zeros(130560, dtype="<i2")
    for active in [False, True]:
        if active:
            arr[48 * 967 - 1] = -32768
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, 48000, 0, "NONE", "raw"))
            f.writeframes(arr.tobytes())
        summary = clips(tmp_path, {"turns": [row]})
        assert summary[0]["last_gt_minus60dB_ms"] == (117 if active else None)
    path.write_bytes(path.read_bytes()[:-256])
    with pytest.raises(ValueError):
        pcm(path)
    for bad in ["../one.wav", r"..\one.wav", "a:b.wav", "file.pcm"]:
        with pytest.raises(ValueError):
            clips(tmp_path, {"turns": [dict(row, clip=bad)]})


def test_brief_gain_is_separate_from_confirmation_and_control():
    from bench.duplex_report import gain_summary

    rows = [turn(i) for i in range(-1, 10)]
    rows[0]["dip_ms"] = 1
    rows[1]["dip_ms"] = -2
    rows[2]["dip_ms"] = 45
    rows[4].update(keyword="да", keyword_ms=312)
    rows[5].update(keyword="нет", keyword_ms=270)
    v = gain_summary(rows)
    assert v["controls_dipped"] == 1 and v["premature"] == 1
    assert v["before_pause"] == 1 and v["advance_ms"] == 45 and v["first_dip_ms"] == 45
    assert v["ordinary"] == 7 and v["preview"] == 2 and v["preview_exact"] == 1
    assert v["preview_ms"] == 291
