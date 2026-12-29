"""Synthetic, in-memory checks of letter alignment and visually justified dots."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from shira.dots import Dots, letters, tile
from shira.printnet import TABLE
from shira.quick_ocr import QuickReader


def ctc(indices):
    return np.eye(len(TABLE) + 1, dtype=np.float32)[indices]


def test_ctc_repeat_collapse_and_trim_preserve_the_original_steps():
    space, e = TABLE[" "], TABLE["е"]
    text, slots = letters(ctc([0, space, space, e, e, 0, e, 0, space, 0]))
    assert text == "ее"
    assert slots.tolist() == [3, 6]
    empty, steps = letters(ctc([0, 0, space]))
    assert not empty and not steps.size


def test_tiles_are_zero_padded_at_both_edges():
    canvas = np.full((32, 192), 1, np.uint8)
    first, last = tile(canvas, 0), tile(canvas, 47)
    assert first.shape == last.shape == (22, 24)
    assert not first[:, :10].any() and first[:, 10:].all()
    assert not last[:, 14:].any() and last[:, :14].all()


class Emissions:
    def __init__(self, word):
        self.word = word

    def run(self, _, inputs):
        assert inputs["ink"].shape == (1, 1, 32, 192)
        return [ctc([i for c in self.word for i in (TABLE[c], 0)])[None]]


def test_only_exact_alignment_may_restore_dots(monkeypatch):
    dots = Dots()
    ink = np.zeros((24, 90), np.uint8)
    region = (0, 0, 90, 24)
    monkeypatch.setattr(dots, "predict", lambda tiles: [0.85, 0.849])
    assert dots.restore(Emissions("елке"), ink, region, "Елке") == "Ёлке"
    assert dots.restore(Emissions("елке"), ink, region, "елке") == "ёлке"
    assert dots.restore(Emissions("елка"), ink, region, "елке") == "елке"
    assert dots.restore(Emissions("sse"), ink, region, "ßе") == "ßе"
    assert dots.restore(None, ink, region, "елке?") == "елке?"
    assert dots.restore(None, ink, region, "Луг") == "Луг"


def test_same_ocr_label_can_produce_both_spellings_from_pixels():
    dots = Dots()
    reader = QuickReader(Path("models/glyph_check.onnx"))
    font = ImageFont.truetype("assets/fonts/NotoSans-Regular.ttf", 18)
    for word in ("Плёс", "Плес", "Тёмный", "Темный"):
        image = Image.new("L", (160, 42), 255)
        ImageDraw.Draw(image).text((5, 2), word, font=font, fill=0)
        got = dots.restore(
            reader.net, np.asarray(image), (0, 0, *image.size), word.replace("ё", "е")
        )
        assert got == word


def test_synthetic_cases_are_disjoint_after_case_and_yo_folding(monkeypatch):
    pytest.importorskip("torch")
    from bench import train_dots

    sets = train_dots.word_sets()
    assert len(sets) == 3
    assert len(set.union(*sets)) == sum(map(len, sets))
    monkeypatch.setattr(train_dots, "WORDS", [["слёт"], ["СЛЕТ"], ["река"]])
    with pytest.raises(ValueError, match="Overlapping"):
        train_dots.word_sets()
