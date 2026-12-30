"""Clock integrity, profile isolation and onset cancellation for cl15."""

from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np
import pytest

from bench.voice_entry_fit import trajectory
from shira.mel import letters
from shira.mel_entry import TEMPLATE, adjust, clock, encode, initial, locate, normalized
from shira.mel_groups import Cue
from shira.mel_sampler import DesktopVoice


def signals(text):
    t = text.replace("+", "")
    _, h = letters(text)
    return t, h, tuple(locate(t, h))


@pytest.mark.parametrize(
    "text",
    [
        "использ+ую в в+осемь.",
        "испр+авила. в в+осемь и в в+осемь.",
        "в в+осемь.",
        "испр+авила адрес.",
    ],
)
def test_entry_never_changes_text_length_or_the_stress_annotations(text):
    plain, h, cues = signals(text)
    assert bool(cues)
    hold = h.copy()
    x = np.zeros((1, len(plain), 2), dtype="f")
    d = np.full(len(plain), 7, dtype=int)
    region = np.zeros(len(plain), bool)
    original = x.copy()
    for a, b, _ in cues:
        region[a:b] = True

    def auxiliary(new, *args):
        assert "+" in new
        n = len(new.replace("+", ""))
        assert n == len(plain) + len(cues)
        return np.ones((1, n, 2), "f"), None

    with patch("shira.mel_entry.alternative", auxiliary):
        y = encode(text, cues, None, None, x)
    assert y.shape == x.shape
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(y[:, ~region], 0)
    assert np.sum(y > 0) >= 4
    altered = clock(d, cues, 1.09)
    np.testing.assert_array_equal(d, 7)
    np.testing.assert_array_equal(d[~region], altered[~region])
    np.testing.assert_array_equal(h, hold)
    for a, b, k in cues:
        np.testing.assert_array_equal(
            altered[a:b], [12, 8, 10] if k == "initial" else [9, 5, 8]
        )


def test_multiple_onsets_preserve_local_indices():
    text = "испр+авила. в в+осемь и в в+осемь."
    plain, h, cues = signals(text)
    x = np.zeros((1, len(plain), 1), "f")

    def aux(new, *args):
        data, _ = letters(new)
        return data[None, :, None].astype("f"), None

    with patch("shira.mel_entry.alternative", aux):
        y = encode(text, cues, None, None, x)
    assert len(cues) == 3
    expected = letters("в в+осемь.")[0][:3]
    for a, b, k in cues[1:]:
        np.testing.assert_allclose(
            y[0, a:b, 0], expected * np.asarray([0.65, 0.81, 0.14])
        )
    assert not tuple(locate("использую", np.zeros((9, 3)), narrow=True))
    assert [c.kind for c in locate(plain, h, narrow=True)] == ["initial"]


@pytest.mark.parametrize(
    "text",
    [
        "исп+ользую в в+оскресенье.",
        "+исповедь.",
        "в в+осемьдесят.",
        "я испр+авила.",
        "в в+осьмом.",
        "восемь.",
        "в+осемь в+ечера.",
        "сегодня в в+етер.",
    ],
)
def test_positive_and_negative_word_boundaries(text):
    t, _, cues = signals(text)
    assert len(cues) == int(t.startswith("использ"))


def test_profile_cannot_change_silence_or_later_words():
    m = np.full((2, 39, 100), -7.0, "f")
    m[1, 7:17, 6:20] = 2.0
    m[1, 7:17, 46:57] = 1.0
    old = m.copy()
    assert TEMPLATE.shape == (5, 26)
    np.testing.assert_array_equal(initial(m[0], 30), m[0])
    np.testing.assert_array_equal(initial(m[1], 8), m[1])
    np.testing.assert_array_equal(initial(m[1], 60), m[1])
    a = initial(m[1], 30)
    assert a.dtype == np.float32 and np.isfinite(a).all()
    assert not np.array_equal(a, m[1])
    np.testing.assert_array_equal(a[:6], m[1, :6])
    np.testing.assert_array_equal(a[19:], m[1, 19:])
    np.testing.assert_array_equal(m, old)
    tracks, valid = trajectory(m, np.array([18, 18]))
    np.testing.assert_array_equal(valid, [False, True])
    np.testing.assert_allclose(tracks[1], normalized(m[1, 7:17:2]))
    np.testing.assert_allclose(normalized(m[1]), normalized(m[1] + 0.25), atol=1e-5)


def test_repeated_preposition_energy_locality():
    d = np.array([9, 5, 8, 12, 8, 5])
    x = np.full((1, 24, 200), -0.27, "f")
    y = adjust(d, [Cue(0, 3, "clock")], x).reshape(-1, 100)
    np.testing.assert_array_equal(x, np.float32(-0.27))
    assert y[3, 0] > -0.27 > y[11, 0]
    np.testing.assert_array_equal(y[22:], np.float32(-0.27))
    np.testing.assert_array_equal(
        adjust(np.array([8, 0, 7]), [Cue(0, 3, "clock")], x), x
    )
    long = np.full(2048, 1)
    np.testing.assert_array_equal(clock(long, [Cue(0, 3, "clock")], 1.09), long)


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


def test_applied_once_and_early_stop_isolated(local_voice):
    v = local_voice
    target = "Исправила. В восемь."
    guard = "Испра́вила. В во́семь."
    other = "Перенесли на шесть."

    def speak(t):
        return np.concatenate(list(v.stream(t, style="calm")))

    expected = speak(target)
    marked = speak(guard)
    untouched = speak(other)
    v.entry = True
    y = speak(target)
    assert not np.array_equal(y, expected)
    np.testing.assert_array_equal(speak(guard), marked)
    np.testing.assert_array_equal(speak(other), untouched)
    stop = Event()
    chunks = v.stream(target, style="calm", cancel=stop.is_set)
    first = next(chunks)
    np.testing.assert_array_equal(first, y[: len(first)])
    stop.set()
    assert list(chunks) == []
    np.testing.assert_array_equal(speak(other), untouched)
    np.testing.assert_array_equal(speak(target), y)
    v.entry = False
    np.testing.assert_array_equal(speak(target), expected)


def test_released_scope_preserves_the_comparison_conditions(local_voice):
    v = local_voice

    def speak(t, g=False, e=False):
        v.groups, v.entry = g, e
        return np.concatenate(list(v.stream(t)))

    from inspect import signature

    params = signature(DesktopVoice).parameters
    defaults = params["groups"].default, params["entry"].default
    assert defaults == ("expressive", "expressive")
    for line in (
        "В восемь закончится матч.",
        "Использую другой цвет.",
        "Впереди длинная дорога.",
        "Сегодня я выиграю!",
        "И́справила имя в письме.",
        "Пришлю́ книгу завтра.",
    ):
        np.testing.assert_array_equal(speak(line, *defaults), speak(line))
    for line, g, e in (
        ("Исправила. В семь.", False, "prior"),
        ("Пришлю ответ завтра.", "aligned", False),
        ("Настоящее изобретение!", "aligned", False),
    ):
        y = speak(line, *defaults)
        assert not np.array_equal(y, speak(line))
        np.testing.assert_array_equal(y, speak(line, g, e))
    for line in (
        "Исправила, пришлю новое имя завтра.",
        "Пришлю настоящее изделие из дерева.",
    ):
        y = speak(line, *defaults)
        np.testing.assert_array_equal(y, speak(line, "aligned", "prior"))
