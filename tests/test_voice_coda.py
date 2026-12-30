"""Right context may condition a release. It must not extend the text clock."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from bench.voice_clock import BASE
from bench.voice_coda import samples
from bench.voice_emphasis import active
from shira import mel_coda as m
from shira.mel_clusters import Clusters


def test_coda_panels_are_disjoint_and_balanced():
    from collections import Counter

    seen = set()
    for transfer in (False, True):
        rows = samples(transfer)
        assert Counter(word for _, _, word, _ in rows) == {
            "путь": 8,
            "запись": 8,
            "надпись": 8,
        }
        for _, text, word, _ in rows:
            assert text.rstrip(".!,").endswith(word)
            assert text not in seen
            seen.add(text)


@pytest.mark.parametrize(
    "text",
    [
        "путь.",
        "вот +это путь!",
        "в+ыбирай путь.",
        "с+амый кор+откий путь?",
        "д+олгий путь к д+ому.",
        "з+апись.",
        "моя п+одпись.",
        "начн+у зап+ись.",
        "сотр+и н+адпись?",
        "чт+обы уд+алить з+апись н+ужно подтвержд+ение.",
        "удал+и з+апись:",
    ],
)
def test_unrelated_endings_are_not_rewritten(text):
    assert m.locate(text, outgoing=True) is None


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("с+амый д+олгий путь!", m.PATH),
        ("+эта н+адпись.", m.LABEL),
        ("начн+у з+апись,", m.RECORD),
    ],
)
def test_held_encoder_dimensions_and_syllable_clock(text, key):
    assert m.locate(text, outgoing=True) is key
    if text.endswith(","):
        assert m.locate(text, outgoing=False) is None
    n = len(text.replace("+", ""))
    x = np.zeros((1, n, 6), "f")

    class Encoder:
        def run(self, outputs, inputs):
            assert inputs["ids"].shape == (1, n - 1 + len(key.cue.replace("+", "")))
            assert inputs["style"] is self
            return np.ones((1, inputs["ids"].shape[1], 6), "f"), None

    enc = Encoder()
    y = m.encode(text, key, enc, enc, x)
    assert y.shape == x.shape and y.dtype == x.dtype and not x.any()
    np.testing.assert_allclose(y[0, -len(key.weights) - 1 : -1, 0], key.weights)
    assert not y[:, -1].any()
    assert not y[:, : -len(key.weights) - 1].any()
    spans = np.full(n, 23, "i8")
    out = m.timing(spans, key, 1.09)
    assert out.shape == spans.shape and out.dtype == spans.dtype
    assert np.all(spans == 23)
    if key is m.PATH:
        assert out[-8:].tolist() == [7, 11, 0, 5, 6, 4, 3, 7]
        assert np.all(out[:-8] == 23)
    else:
        assert out[-len(key.frames) :].tolist() == list(key.frames)
        assert np.all(out[: -len(key.frames)] == 23)


@pytest.mark.skipif(
    not (BASE / "mel/flow.onnx").is_file(), reason="needs local cl15 runtime"
)
def test_guarded_paths_with_actual_stream():
    root = Path("models")
    v = active(BASE, root)
    v.clusters = Clusters.load(root / "voice_clusters.npz", v.identity)
    v.fast_cpu = False

    def speech(text, **kwargs):
        return np.concatenate(list(v.stream(text, seed=7, **kwargs)))

    def changed(text, **kwargs):
        y = speech(text, **kwargs)
        with patch.object(m, "locate", return_value=None):
            original = speech(text, **kwargs)
        return not np.array_equal(y, original)

    assert changed("Нашла короткий путь.")
    assert changed("Увеличу надпись.")
    for text, params in [
        ("Выбери другой путь?", {}),
        ("Покажи н+адпись.", {}),
        ("Покажи на́дпись.", {}),
        ("Теперь я знаю короткий путь!", {"mode": "elated"}),
    ]:
        assert not changed(text, **params)
    v.clusters = None
    assert not changed("Нашла короткий путь.")
