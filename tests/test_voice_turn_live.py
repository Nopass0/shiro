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
from shira.mel_turn import Rest, extend, plan, regions
from shira.vocos import HOP


def test_challenge_is_disjoint_and_fixed():
    rows = list(board())
    assert signature(rows) == SIGNATURE
    keys = {canonical(row[2]) for row in rows}
    assert len(rows) == len(keys) == 48
    assert not keys.intersection(canonical(row[2]) for row in previous())
    assert len([row for row in rows if row[0] == "protected"]) == 12


def test_require_both_word_boundary_and_sustained_deep_gap():
    text = "пора. ты готов?"
    d = np.full(len(text), 8)
    n = int(d.sum())
    boundary = int(d[:4].sum())
    selected = tuple(regions(text))
    z = np.zeros((1, n // 2, 200), "f")
    mel = z.reshape(-1, 100)
    mel[:20] = -3
    assert not plan(text, d, selected, 1.09, z)
    mel[boundary + 2 : boundary + 5] = -3
    assert not plan(text, d, selected, 1.09, z)
    mel[boundary + 5 : boundary + 9] = -3
    assert not plan(text, d, (), 1.09, z)
    assert plan(text, d, selected, 1.09, z) == (Rest(boundary + 5, 18),)
    assert not plan(text, d, selected, 1.09, z[:, :-2])


def test_immutable_phones_and_no_repeated_chunk_when_inserting_quiet():
    x = np.full(30 * HOP, 1200, "<i2")
    x[4 * HOP : 5 * HOP] = 6
    x[12 * HOP : 13 * HOP] = 5
    x[20 * HOP : 21 * HOP] = 0
    x[20 * HOP + 130] = 400
    x[22 * HOP : 23 * HOP] = 101
    rests = (Rest(4, 7), Rest(12, 18), Rest(20, 8), Rest(22, 4), Rest(25, 9))
    saved = x.copy()
    result = extend(x, 0, rests)
    assert result.dtype == x.dtype
    assert len(result) == len(x) + 25 * HOP
    np.testing.assert_array_equal(x, saved)
    np.testing.assert_array_equal(result[: 4 * HOP], x[: 4 * HOP])
    np.testing.assert_array_equal(result[12 * HOP : 19 * HOP], x[5 * HOP : 12 * HOP])
    np.testing.assert_array_equal(result[38 * HOP :], x[13 * HOP :])
    assert extend(x, 0, rests[2:]) is x
    for block in (1, 2, 3, 4, 5, 8, 16, 24, 64):
        chunks = [
            extend(x[i : i + block * HOP], i, rests)
            for i in range(0, len(x), block * HOP)
        ]
        np.testing.assert_array_equal(np.concatenate(chunks), result)


@pytest.mark.parametrize("word", ("спят", "петь", "ночь", "знак", "дуб"))
def test_do_not_hold_a_stop_closure_before_release(word):
    text = word + ". а дальше?"
    d = np.full(len(text), 8)
    n = int(d.sum())
    a = int(d[: len(word)].sum())
    selected = tuple(regions(text))
    z = np.zeros((1, n // 2, 200), "f")
    mel = z.reshape(-1, 100)
    mel[a - 2 : a + 6] = -3
    assert not plan(text, d, selected, 1.09, z)
    mel[a + 9 : a + 15] = -3
    assert plan(text, d, selected, 1.09, z) == (Rest(a + 11, 18),)


@pytest.mark.parametrize("phase", ("prior", True))
def test_real_voice_resets_after_interrupt(tmp_path, phase):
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
    voice.turn_pauses = phase
    current = render(text)
    assert voice.synth._rests == ()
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
