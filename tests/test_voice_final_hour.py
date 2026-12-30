"""Scope and cancellation invariants for final-hour and strong voice cues."""

from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np
import pytest

from bench.voice_final_hour import (
    conditions,
    experimental_clock,
    extended,
    last_syllable,
    level,
)
from shira.mel import letters
from shira.mel_entry import clock, encode, final_hour
from shira.mel_sampler import DesktopVoice


@pytest.mark.parametrize("word", ("в восемь.", "в восемь!", "в восемь?"))
def test_clock_only_changes_the_last_repeated_pair(word):
    plain = "в восемь и " + word
    (cue,) = final_hour(plain)
    assert cue.left == len(plain) - len(word)
    assert cue.right == cue.left + 3
    d = np.full(len(plain), 5, dtype="i4")
    d[cue.left : cue.right + 5] = (12, 0, 10, 20, 5, 4, 3, 2)
    before = d.copy()
    for longer in (False, True):
        z = last_syllable(clock(d, (cue,), 1.09), cue, 1.09, longer)
        np.testing.assert_array_equal(d, before)
        np.testing.assert_array_equal(z[: cue.left], before[: cue.left])
        assert z[-1] == d[-1]
        expected = (16, 6, 7, 7, 2) if longer else (15, 7, 7, 7, 2)
        np.testing.assert_array_equal(z[cue.left : -1], (9, 5, 8, *expected))
        expected = np.zeros((1, (int(z.sum()) + 1) // 2, 200), dtype="f")
        loud = level(z, cue, expected)
        np.testing.assert_array_equal(expected, 0)
        assert 0.0 < loud.max() <= 2.5001 / 17.372
        assert loud.min() == 0.0
        lo = int(z[: cue.right + 2].sum())
        hi = int(z[:-1].sum())
        np.testing.assert_array_equal(loud.reshape(-1, 100)[:lo], 0)
        np.testing.assert_array_equal(loud.reshape(-1, 100)[hi:], 0)
    d[0] = 2030
    np.testing.assert_array_equal(last_syllable(d, cue, 1.09), d)


@pytest.mark.parametrize(
    "line",
    [
        "в восемь утра.",
        "в восемьдесят.",
        "до восьми.",
        "в восемь, потом в девять.",
        "в восьмом ряду.",
        "восемь!",
        "без пяти восемь.",
        "в восемь",
        "в восемь\n",
        "в во́семь.",
        "был готов восемь.",
        "в воскресенье.",
        "двадцать восемь!",
    ],
)
def test_preserve_other_numbers_and_early_positions(line):
    assert not final_hour(line)


def test_acoustic_context_does_not_read_an_inserted_word():
    text = "в в+осемь и в в+осемь!"
    plain = text.replace("+", "")
    (cue,) = final_hour(plain)
    x = np.zeros((1, len(plain), 4), "f")
    seen = []

    def fake(hint, *args):
        seen.append(hint)
        size = len(letters(hint)[0])
        return np.ones((1, size, 4), "f"), None

    with patch("shira.mel_entry.alternative", fake):
        y = encode(text, (cue,), None, None, x)
        z = extended(text, cue, None, None, x)
    assert seen == ["в в+осемь и в, в+осемь!"] * 2 + ["в в+осемь и в в+осемь а."]
    for q in y, z:
        assert q.shape == x.shape
        np.testing.assert_array_equal(q[:, : cue.left], 0)
        np.testing.assert_array_equal(q[:, -1], 0)
        assert np.all(q[:, cue.left : cue.right] > 0)
    np.testing.assert_array_equal(x, 0)
    np.testing.assert_array_equal(y[:, cue.right :], 0)
    assert np.all(z[:, cue.right + 1 : -1] > 0)


@pytest.mark.parametrize("mode", ("auto", "angry", "elated"))
def test_frozen_population_and_protected_text(mode):
    rows, arms, pairs = conditions(mode)
    assert set(arms) == (
        {"plain", "aligned", "extended"} if mode == "auto" else {"plain", "aligned"}
    )
    assert len(rows) == (48 if mode == "auto" else 72)
    assert len(pairs) == (3 if mode == "auto" else 1)


@pytest.fixture
def local_voice(tmp_path):
    source = Path("runs/mel90-base")
    if not (source / "mel/flow.onnx").is_file():
        pytest.skip("requires local cl15")
    try:
        for name in ("mel", "accent.bin"):
            (tmp_path / name).symlink_to(
                (source / name).resolve(), target_is_directory=name == "mel"
            )
        for p in Path("models").glob("voice_*.npz"):
            (tmp_path / p.name).symlink_to(p.resolve())
    except OSError:
        pytest.skip("local test profiles are not linked")
    v = DesktopVoice(
        tmp_path, threads=1, groups=False, cadence=False, entry=False, bridge=False
    )
    if not v.clusters or not v.boundaries:
        pytest.skip("incomplete cl15 profile")
    v.fast_cpu = False
    return v


def test_strong_uses_the_same_vowel_clock_and_can_be_cancelled(local_voice):
    v = local_voice

    def speak(text, mode="auto", active=True):
        v.groups, v.entry = ("strong", "hour") if active else ("clear", "narrow")
        if active:
            with experimental_clock(v, "aligned"):
                return np.concatenate(list(v.stream(text, mode=mode, seed=1821)))
        return np.concatenate(list(v.stream(text, mode=mode, seed=1821)))

    for mode in ("elated", "angry"):
        text = "Это настоящее испытание!"
        current = speak(text, mode, False)
        changed = speak(text, mode)
        assert len(current) == len(changed)
        assert not np.array_equal(current, changed)
        cancel = Event()
        with experimental_clock(v, "aligned"):
            stream = v.stream(text, mode=mode, cancel=cancel.is_set, seed=1821)
            first = next(stream)
            np.testing.assert_array_equal(first, changed[: len(first)])
            cancel.set()
            assert not list(stream)
        np.testing.assert_array_equal(speak(text, mode), changed)
        for guard in ("Это настоящее имя́.", "В восемь.", "Открыла первую страницу."):
            np.testing.assert_array_equal(speak(guard, mode), speak(guard, mode, False))
    text = "Исправила. В восемь."
    assert not np.array_equal(speak(text), speak(text, "auto", False))
    for text in ("В восемь утра.", "В во́семь.", "Исправила встречу."):
        np.testing.assert_array_equal(speak(text), speak(text, active=False))


@pytest.mark.parametrize(
    "text,wanted",
    [
        ("в восемь.", True),
        ("в восемь?", True),
        ("в восемь утра.", False),
        ("в восемь и десять.", False),
        ("приходи в восемь.", False),
        ("хорошо, в восемь.", True),
        ("когда? в восемь.", True),
        ("прекрасно! в восемь.", True),
        ("в восемь. в восемь!", True),
        ("прибыла. примерно в восемь.", False),
        ("я готов в восемь.", False),
        ("запомнила, в восемьдесят.", False),
    ],
)
def test_isolated_clock_preserves_duration_from_first_vowel(text, wanted):
    cues = final_hour(text, isolated=True)
    assert bool(cues) == wanted
    if wanted:
        d = np.full(len(text), 6, "i")
        a, b, tag = cues[0]
        before = d.copy()
        d[a:b] = (13, 0, 9)
        y = clock(d, cues, 1.09)
        np.testing.assert_array_equal(y[:a], before[:a])
        np.testing.assert_array_equal(y[a:b], [9, 5, 8])
        np.testing.assert_array_equal(y[b:], before[b:])
        assert text[a:b] == "в в" and text[b] == "о" and tag == "clock"


def test_expression_gate_honours_cancel_user_stress_and_discrete_affect(local_voice):
    v = local_voice
    v.groups = v.entry = "expressive"

    def speak(t, mode="auto", expr=None, *, legacy=False):
        v.groups, v.entry = (
            ("clear", "narrow") if legacy else ("expressive", "expressive")
        )
        return np.concatenate(list(v.stream(t, mode=mode, expression=expr, seed=1554)))

    t = "Исправила. В восемь."
    current = speak(t, legacy=True)
    adjusted = speak(t)
    assert not np.array_equal(current, adjusted)
    stop = Event()
    it = v.stream(t, seed=1554, cancel=stop.is_set)
    first = next(it)
    np.testing.assert_array_equal(first, adjusted[: len(first)])
    stop.set()
    assert list(it) == []
    for phrase in (
        "Исправила в восемь.",
        "Записала. В во́семь.",
        "В восемь утра.",
        "Испо́льзую экран.",
    ):
        np.testing.assert_array_equal(speak(phrase), speak(phrase, legacy=True))
    send = "Пришлю тебе новую запись."
    for name, expr in (
        (
            "elated",
            {"tone": 0.85, "strength": 0.84, "delivery": "joy", "intent": "ликуя"},
        ),
        (
            "angry",
            {
                "tone": -0.94,
                "strength": 0.91,
                "delivery": "serious",
                "intent": "сердито",
            },
        ),
    ):
        for text in (send, "Исправила название.", "Настоящее искусство!", "В восемь."):
            direct = speak(text, name)
            default = speak(text, name, legacy=True)
            from_state = speak(text, expr=expr)
            base = speak(text, expr=expr, legacy=True)
            active = name == "elated" and text != "В восемь."
            assert np.array_equal(direct, default) != active
            assert np.array_equal(from_state, base) != active
            np.testing.assert_array_equal(speak(text, name), direct)
        keep = {**expr, "nuance": False}
        np.testing.assert_array_equal(
            speak(send, expr=keep), speak(send, expr=keep, legacy=True)
        )
    np.testing.assert_array_equal(speak(t), adjusted)
