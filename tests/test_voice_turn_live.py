"""Exercise ordinary cl15 synthesis and cancellation at punctuation."""

from pathlib import Path

import numpy as np
import pytest

from bench.voice_challenge import canonical
from bench.voice_endings import signature
from bench.voice_turn_board import board as previous
from bench.voice_turn_homes import SIGNATURE, board
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice
from shira.vocos import HOP


def test_challenge_is_disjoint_and_fixed():
    rows = list(board())
    assert signature(rows) == SIGNATURE
    keys = {canonical(row[2]) for row in rows}
    assert len(rows) == len(keys) == 48
    assert not keys.intersection(canonical(row[2]) for row in previous())
    assert len([row for row in rows if row[0] == "protected"]) == 12


def test_real_voice_resets_after_interrupt(tmp_path):
    base = Path("runs/mel90-base")
    if not (base / "mel/flow.onnx").is_file():
        pytest.skip("local cl15 graphs required")
    if not (base / "voice_boundaries.npz").is_file():
        try:
            for name in ("mel", "accent.bin"):
                (tmp_path / name).symlink_to(
                    (base / name).resolve(), target_is_directory=name == "mel"
                )
            for weight in Path("models").glob("voice_*.npz"):
                (tmp_path / weight.name).symlink_to(weight.resolve())
        except OSError:
            pytest.skip("cannot link local profiles")
        base = tmp_path
    voice = DesktopVoice(base, threads=1, turn_pauses=False)
    if voice.identity != SOURCE or not voice.tint or not voice.boundaries:
        pytest.skip("requires calibrated cl15 profiles")
    voice.fast_cpu = False

    def render(t, **kw):
        return np.concatenate(list(voice.stream(t, **kw)))

    text = "Спасибо. Это было вовремя!"
    opts = [
        ("Спаси́бо. Это было вовремя!", {}),
        ("Хм, интересно. Заглянем ещё раз?", {"style": "curious"}),
        ("Сравним их, когда ты вернёшься.", {}),
        (text, {"mode": "elated"}),
        (text, {"mode": "angry"}),
        (text, {"expression": {"tint": False}}),
        (text, {"expression": {"breath": True}}),
        (text, {"prior_mark": ","}),
    ]
    baseline = render(text)
    unchanged = [render(t, **kw) for t, kw in opts]
    voice.turn_pauses = True
    current = render(text)
    assert 2 * HOP <= len(current) - len(baseline) <= 54 * HOP
    playing = True
    stream = voice.stream(text, cancel=lambda: not playing)
    first = next(stream)
    np.testing.assert_array_equal(first, current[: len(first)])
    playing = False
    assert list(stream) == []
    assert list(voice.stream(text, cancel=lambda: True)) == []
    np.testing.assert_array_equal(render(text), current)
    for (t, kw), y in zip(opts, unchanged, strict=True):
        np.testing.assert_array_equal(render(t, **kw), y)
    voice.turn_pauses = False
    np.testing.assert_array_equal(render(text), baseline)
