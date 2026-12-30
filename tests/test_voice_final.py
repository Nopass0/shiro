"""Regression guards for the cl15 sentence-final duration reference."""

import json
from pathlib import Path

import numpy as np
import pytest

from shira import mel_final as mf
from shira.mel import letters


def test_reproduced_word_clock_and_disjoint_partitions():
    report = json.loads(Path("reports/voice_final_fit.json").read_text())
    assert report["train"]["words"] == 19318
    assert report["valid"]["letters"] == 14884
    assert report["direct"]["words"] == 486
    np.testing.assert_array_equal(mf.COEFFICIENTS, np.asarray(report["weights"], "f"))
    for group in ("valid", "direct"):
        row = report[group]
        assert row["fit_mae"] < 0.85 * row["median_mae"]


def test_letter_features_exclude_accent_token():
    word = "за+явками"
    f = mf.features(word)
    assert f.shape == (8, 34)
    assert f.dtype == np.float32
    assert mf.reference(word).argmax() == 2
    assert mf.reference("рук+и").argmax() == 3
    assert mf.reference("р+уки").argmax() == 1
    assert mf.reference("прикреплён").argmax() == 8
    with pytest.raises(ValueError):
        mf.features("улицы")


def example(text, frames):
    plain = text.replace("+", "")
    spans = np.full(len(plain), 6, np.int64)
    spans[-len(frames) - 1 : -1] = frames
    return spans


def test_conservative_selection_and_protection():
    d = [13, 17, 24, 8, 8, 4, 4, 3]
    text = "со ст+арыми за+явками."
    spans = example(text, d)
    assert mf.locate(text, spans, 1.09) == "за+явками"
    assert mf.locate(text[:-1] + "?", spans, 1.09) is None
    assert mf.locate(text[:-1] + ",", spans, 1.09) is None
    assert mf.locate(text, spans, 2.0) is None
    spans[-3] = 11
    assert mf.locate(text, spans, 1.09) is None
    spans = example("ещё одн+о очк+о!", [15, 7, 5, 8])
    assert mf.locate("ещё одн+о очк+о!", spans, 1.09) is None
    spans[-7] = 24
    assert mf.locate("ещё одн+о очк+о!", spans, 1.09) == "очк+о"


def test_compressed_mode_keeps_moderate_peaks_and_respects_speed():
    text = "я узн+ала г+олос д+иктора!"
    spans = example(text, [15, 18, 11, 8, 6, 3, 3])
    assert mf.locate(text, spans, 1.09) == "д+иктора"
    assert mf.locate(text, spans, 1.09, compressed=True) is None
    text = "со ст+арыми за+явками."
    spans = example(text, [13, 17, 24, 8, 8, 4, 4, 3])
    assert mf.locate(text, spans, 1.28, compressed=True) == "за+явками"
    assert mf.locate(text, spans, 1.35, compressed=True) is None
    text = "ещё одн+о очк+о!"
    spans = example(text, [15, 7, 5, 8])
    spans[-7] = 24
    assert mf.locate(text, spans, 1.09, compressed=True) == "очк+о"


@pytest.mark.parametrize(
    "word",
    (
        "ф+айл",
        "к+люч",
        "кл+юч",
        "ферз+я",
        "п+ешку",
        "м+аяк",
        "откр+ытку",
        "испр+авлю",
        "+угол+ок",
        "н+адпись",
        "ш+иро",
        "сп+ешки",
        "р+ук+и",
        "к+от",
        "слон",
        "сегодня",
    ),
)
def test_no_conflict_with_tuned_word_or_unreliable_stress(word):
    text = "это " + word + "."
    n = len(word.replace("+", ""))
    spans = example(text, [21] + [3] * (n - 1))
    assert mf.locate(text, spans, 1.09) is None


def test_not_a_spoken_continuation():
    word = "за+явками"
    text = "со ст+арыми " + word + "."
    sp = example(text, [13, 17, 24, 8, 8, 4, 4, 3])
    x = np.zeros((1, len(sp), 256), "f")

    class Encoder:
        def run(self, _, inputs):
            n = inputs["ids"].shape[1]
            assert n > len(sp)
            return np.ones((1, n, 256), "f"), np.zeros((1, n), "f")

    y = mf.encode(text, word, None, Encoder(), x)
    assert y.shape == x.shape and not x.any()
    assert np.all(y[:, -1] == 0)
    assert np.all(y[:, -8:-1] > 0)
    assert np.max(y) <= 0.83
    assert np.all(y[:, :-13] == 0)
    for rate in (0.9, 1.0, 1.09, 1.25):
        z = mf.timing(text, word, sp, rate)
        assert z.shape == sp.shape
        np.testing.assert_array_equal(z[:-11], sp[:-11])
        assert (z[-9:] >= 2).all()
        assert z[-3] + z[-2] > sp[-3] + sp[-2]
        assert z[-7] < sp[-7]
        assert len(z) == len(letters(text)[0])


def test_no_nonrussian_symbols_in_untrusted_word():
    for text in (
        "это 2028.",
        "это ф+ормат2.",
        "это .",
        "это #ий.",
        "ф+ормат.",
        "это просто слово",
    ):
        assert mf.locate(text, example(text, [6, 5]), 1.09) is None
