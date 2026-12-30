"""The four rare forms stay local to qualified segments of the cl15 reader."""

from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from bench.voice_board import absent, samples
from bench.voice_clock import BASE
from bench.voice_emphasis import active
from shira import mel_coda as m
from shira.mel_clusters import Clusters
from shira.mel_diction import Diction
from shira.mel_emphasis import SOURCE


def test_panels_and_word_metric():
    dev = samples(False)
    new = samples(True)
    assert len({s for _, s, _, _ in dev + new}) == len(dev) + len(new)
    assert Counter(w for _, _, w, _ in new) == dict.fromkeys(
        ("конь", "пешку", "ферзя", "ключ"), 10
    )
    assert absent("белый кон гуляет", "конь")
    assert not absent("белый конь гуляет", "конь")
    assert absent("я вижу ключ и надпись", "ключ")


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("конь и коньк+и.", "к+онь и коньк+и."),
        ("по+ехали на коньк+ах.", "по+ехали на коньк+ах."),
        ("з+амок и ключ+и.", "з+амок и ключ+и."),
        ("поверн+и ключ в з+амке.", "поверн+и ключ в з+амке."),
        ("выбер+и п+ешку?", "выбер+и п+ешку?"),
        ("ищ+и ферз+я?", "ищ+и ферз+я?"),
        ("ферз+я.", "ферз+я."),
        ("кл+юч!", "кл+юч!"),
        ("а ключ.", "а ключ."),
        ("а п+ешку.", "а п+ешку."),
        ("не вижу пешк+у.", "не вижу пешк+у."),
        ("найд+и ключ,", "найд+и ключ,"),
    ],
)
def test_no_partial_words_or_uncommitted_comma(text, want):
    assert m.prepare(text, outgoing=False) == (want, None)


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("возьм+и п+ешку.", m.PAWN),
        ("виж+у ключ?", m.KEY),
        ("чёрный конь нап+ал на ферз+я,", m.QUEEN),
        ("мой ключ!", m.KEY),
        ("дв+игаю п+ешку,", m.PAWN),
    ],
)
def test_right_context_is_dropped_before_the_acoustic_clock(text, key):
    ready, form = m.prepare(text, outgoing=True)
    assert form is key
    n = len(text.replace("+", ""))
    assert ready.replace("+", "") == text.replace("+", "")
    x = np.zeros((1, n, 256), "f")

    class Encoder:
        def run(self, outputs, inputs):
            length = n - 1 + len(key.cue.replace("+", ""))
            assert inputs["ids"].shape == (1, length)
            return np.ones((1, length, 256), "f"), None

    enc = Encoder()
    d = Diction.load(Path("models/voice_diction.npz"), SOURCE)
    assert d is not None
    y = m.word_features(ready, form, enc, enc, x, d)
    assert y.shape == x.shape and y.dtype == x.dtype and not x.any()
    assert np.all(y[:, -1] == 0) and np.any(y[:, -4] != 0)
    assert (y[:, : n - 1 - len(form.weights)] == 0).all()
    spans = np.full(n, 22, "i8")
    s = m.word_timing(ready, spans, key, 1.09)
    assert s.shape == spans.shape and np.all(spans == 22)
    assert tuple(s[-len(key.frames) :]) == key.frames
    assert np.all(s >= 0)
    assert s[-1 - len(key.frames)] == 1


@pytest.mark.skipif(
    not (BASE / "mel/flow.onnx").is_file(), reason="requires local cl15 graph"
)
def test_only_eligible_automatic_streams_change():
    root = Path("models")
    v = active(BASE, root)
    v.clusters = Clusters.load(root / "voice_clusters.npz", v.identity)
    v.fast_cpu = False

    def speech(text, opts):
        return np.concatenate(list(v.stream(text, seed=233, **opts)))

    def changed(text, **opts):
        x = speech(text, opts)
        with patch.object(m, "prepare", side_effect=lambda s, **kwargs: (s, None)):
            ref = speech(text, opts)
        return not np.array_equal(x, ref)

    assert changed("Я нашла старый ключ.")
    assert changed("Белый конь напал на ферзя.")
    assert changed("Возьми пешку.")
    for phrase, opts in [
        ("Я нашла старый кл+юч.", {}),
        ("Ко́нь напал на ферзя.", {}),
        ("Конь напал на ферз+я.", {}),
        ("Возьми пешку.", {"mode": "elated"}),
        ("Верни ключ в карман.", {}),
    ]:
        assert not changed(phrase, **opts)
    v.clusters = None
    assert not changed("Белый конь напал на ферзя.")
