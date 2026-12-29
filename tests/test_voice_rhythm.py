"""Russian timing, phonetic spelling, cue isolation and real optional playback."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from shira.articulation import ArticulatedFront
from shira.mel import letters
from shira.mel_rhythm import (
    connect,
    genitive,
    initial_fricative,
    internal,
    name_duration,
    round_name,
    shorten,
    syllables,
)
from shira.mel_sampler import DesktopVoice
from shira.pronounce import SYMBOLS


class Echo:
    def __init__(self):
        self.ids = []

    def run(self, _, args):
        ids = args["ids"]
        self.ids.append(ids[0].copy())
        return np.ones((*ids.shape, 3), "f"), np.full(ids.shape, 2, "f")


def encode(text, fn):
    n = len(text.replace("+", ""))
    x = np.zeros((1, n, 3), "f")
    clock = np.zeros((1, n), "f")
    enc = Echo()
    y, t = fn(text, None, enc, x, clock)
    assert x.shape == y.shape and clock.shape == t.shape
    assert x.dtype == y.dtype == clock.dtype == t.dtype == np.float32
    assert np.isfinite(y).all() and np.isfinite(t).all()
    assert not x.any() and not clock.any()
    return enc.ids, y[0, :, 0], t[0]


@pytest.mark.parametrize("name", ("Ши́ро", "ShIro", "Shíro", "Широ", "Ш+иро"))
def test_primary_stress_and_name_spelling(name):
    text = ArticulatedFront().stress(name)
    assert text == "ш+иро."
    ids, h, d = encode(text, round_name)
    assert len(ids) == 1
    assert ids[0][1] == letters(text)[0][1] == SYMBOLS["и"] + 40
    assert ids[0][3] == SYMBOLS["о"] + 40
    assert not h[:2].any() and not h[-1] and not d.any()
    assert 0 < h[2] < h[3] < 1
    before = np.full(5, 2)
    np.testing.assert_array_equal(name_duration(text, before), [2, 9, 6, 4, 7])
    assert (before == 2).all()


@pytest.mark.parametrize(
    "text", ("шир+о.", "шир+окая.", "ш+ирокий.", "п+ервое.", "итог+о.", "мн+ого.")
)
def test_no_substrings_or_manual_override(text):
    assert not encode(text, connect)[0]
    n = len(text.replace("+", ""))
    before = np.zeros(n, dtype="i8")
    assert name_duration(text, before) is before


@pytest.mark.parametrize(
    "word",
    (
        "п+ервого",
        "втор+ого",
        "четвёртого",
        "седьм+ого",
        "восьм+ого",
        "тр+инадцатого",
        "тридц+атого",
    ),
)
def test_ordinal_only_affects_last_four_positions(word):
    text = f"от {word} до {word}."
    ids, h, d = encode(text, genitive)
    expected = letters(text.replace("ого", "ово").replace("+ого", "+ово"))[0]
    np.testing.assert_array_equal(ids[0], expected)
    assert len(ids) == 1
    assert np.sum(h > 0) == np.sum(d > 0) == 8
    assert not h[:3].any() and not h[-1]
    assert not d[:3].any() and not d[-1]


def test_multisentence_attention_tapers_outside_short_window():
    text = "останов+илась. теб+е ещё н+ужно откр+ыть докум+ент?"
    ids, h, d = encode(text, connect)
    assert len(ids) == 1
    i = text.replace("+", "").index(".")
    assert ids[0][i] == SYMBOLS[","]
    assert np.allclose(h[i - 3 : i + 4], 0.43)
    assert not h[i + 13 :].any() and not d[i + 13 :].any()
    for s in ("ог+о! удив+ительно.", "получ+илось? провер+яю.", "да, хорош+о."):
        assert not encode(s, connect)[0]


def test_question_pause_and_word_slots_protected():
    t = "где? вон там. рядом с круглой кнопкой."
    v = np.full(len(t), 14, "i8")
    y = shorten(t, v, v, 1.09)
    i = t.index(".")
    assert 8 <= sum(y[i : i + 2]) <= 14
    np.testing.assert_array_equal(y[:i], v[:i])
    np.testing.assert_array_equal(y[i + 2 :], v[i + 2 :])
    assert np.all(v == 14)
    v[i : i + 2] = [0, 0]
    np.testing.assert_array_equal(shorten(t, v, v, 1.09), v)


def test_vulnerable_syllables_and_early_cancellation():
    t = "снач+ала од+ин +адрес, пот+ом од+ин отв+ет. котёнок. спит."
    ids, h, d = encode(t, internal)
    assert [len(a) for a in ids] == [len(h), len(h) + 2]
    assert (h > 0).any() and (d > 0).any()
    assert np.max(h) < 1
    s = np.full(len(h), 17, "i8")
    at = t.replace("+", "").index("ёнок.")
    s[at : at + 5] = 1
    v = syllables(t, s, 1.09)
    assert v[1] == 8 and v[3] == 8 and v[4] == 16
    np.testing.assert_array_equal(v[at : at + 5], [7, 11, 9, 5, 1])
    assert (s[at : at + 5] == 1).all()
    for word in (
        "од+ин дом.",
        "один +адрес.",
        "рис+унок.",
        "котёнок спит.",
        "где котёнок?",
        "спит ребёнок.",
        "утёнок!",
        "начал+а.",
    ):
        assert not encode(word, internal)[0]
        base = np.full(len(word.replace("+", "")), 23)
        np.testing.assert_array_equal(syllables(word, base, 1.09), base)


BASE = Path("runs/mel90-base")


@pytest.mark.skipif(
    not (BASE / "mel/flow.onnx").is_file(), reason="matching local cl15 graphs required"
)
def test_connected_playback_option_isolated_and_interruption(tmp_path):
    for name in ("accent.bin", "mel"):
        (tmp_path / name).symlink_to(
            (BASE / name).resolve(), target_is_directory=name == "mel"
        )
    for name in ("voice_dialogue.npz", "voice_profile.npz"):
        shutil.copyfile(Path("models") / name, tmp_path / name)
    voice = DesktopVoice(tmp_path, threads=1)
    old = DesktopVoice(tmp_path, threads=1, connected=False)

    def render(net, text):
        return np.concatenate(list(net.stream(text, seed=731)))

    test = "Я поняла. Сейчас посмотрю. А вот и письмо."
    assert len(render(voice, test)) < len(render(old, test))
    text = "У тебя есть минутка?"
    np.testing.assert_allclose(render(voice, text), render(old, text), atol=1)
    stop = []
    stream = voice.stream(test, cancel=lambda: bool(stop))
    assert len(next(stream)) > 0
    stop.append(True)
    assert not list(stream)


@pytest.mark.parametrize("n", (1, 10, 30))
def test_energy_compensation_bounded_and_silent_on_unvoiced(n):
    from shira.mel_rhythm import balance

    text = "похоже. я вижу. иду."
    spans = np.full(len(text), n, "i8")
    pairs = int((spans.sum() + 1) // 2)
    q = np.zeros((pairs, 4), "f")
    assert not balance(text, spans, q).any()
    q[:, 1] = 0.95
    q[pairs // 2 :, 2] = 2.0
    v = balance(text, spans, q)
    assert np.isfinite(v).all() and v.shape == (2 * pairs,) and v.dtype == np.float32
    assert np.max(abs(v)) <= 2.476
    if n == 10:
        assert np.max(v) > 0 and np.min(v) < 0
        assert not balance(text.replace(".", "?"), spans, q).any()


@pytest.mark.parametrize("rate", [1.09 / 1.2, 1.09, 1.09 / 0.82])
def test_starting_fricative_preserves_the_remaining_clock(rate):
    for t in ("ф+иниш!", "финиш уж+е близко.", "ф+иниш"):
        d = np.arange(3, len(t.replace("+", "")) + 3, dtype=np.int64)
        out = initial_fricative(t, d, rate)
        assert out.dtype == d.dtype and d[0] == 3
        assert out[0] == round(12 * rate / 1.09)
        np.testing.assert_array_equal(out[1:], d[1:])
        assert initial_fricative(t, out, rate) is out
    for t in (
        "фотогр+афия",
        "ф+инишная прям+ая",
        "ф+иниширует",
        "финиш+а",
        "ф+иниши",
        "уже ф+иниш",
        "фин+иш!",
        "ф+ерзь",
        "ф+айлы",
    ):
        d = np.full(len(t.replace("+", "")), 5, dtype=np.int64)
        assert initial_fricative(t, d, rate) is d
