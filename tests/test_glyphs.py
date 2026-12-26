"""Offline icon encoder regressions. Every test image is made in memory."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from shira.glyph_contours import _triplets
from shira.glyph_vocab import NAMES
from shira.glyphs import Glyphs, _describe_pixels, _intent, ink
from shira.icons import LABELS

cv2.setNumThreads(1)


@pytest.fixture(scope="module")
def engine():
    path = Path(__file__).resolve().parents[1] / "models"
    return Glyphs(path)


def canvas(size=14, dark=False, border=False):
    image = np.full((90, 326, 3), 30 if dark else 245, np.uint8)
    fg = (230, 230, 230) if dark else (25, 25, 25)
    h = size // 2
    for i, k in enumerate(("close", "plus", "menu", "minimize", "dots", "maximize")):
        x, y = 29 + 53 * i, 42
        if border:
            cv2.rectangle(image, (x - 20, y - 20), (x + 20, y + 20), (138, 138, 138), 1)
        if k == "close":
            cv2.line(image, (x - h, y - h), (x + h, y + h), fg, 1, cv2.LINE_AA)
            cv2.line(image, (x + h, y - h), (x - h, y + h), fg, 1, cv2.LINE_AA)
        if k == "maximize":
            cv2.rectangle(image, (x - h, y - h), (x + h, y + h), fg, 1, cv2.LINE_AA)
        if k in {"plus", "minimize"}:
            cv2.line(image, (x - h, y), (x + h, y), fg, 1, cv2.LINE_AA)
        if k == "plus":
            cv2.line(image, (x, y - h), (x, y + h), fg, 1, cv2.LINE_AA)
        if k == "menu":
            for dy in (-h + 1, 0, h - 1):
                cv2.line(image, (x - h, y + dy), (x + h, y + dy), fg, 1, cv2.LINE_AA)
        if k == "dots":
            for dx in (-h + 1, 0, h - 1):
                cv2.circle(image, (x + dx, y), max(1, h // 5), fg, -1, cv2.LINE_AA)
    return image


def test_vocab_and_runtime(engine):
    assert NAMES[: len(LABELS)] == tuple(LABELS)
    assert len(set(NAMES)) == len(NAMES)
    assert engine.net.get_session_options().intra_op_num_threads == 1
    assert engine.net.get_providers() == ["CPUExecutionProvider"]


def test_triplet_integer_centers():
    # Odd-width strokes five pixels apart regress with ties-to-even rounding.
    parts = [(20, 10, 13, 3), (20, 15, 13, 3), (20, 20, 13, 3)]
    assert list(_triplets(parts)) == [(18, 8, 35, 25)]
    assert not list(_triplets(parts[:-1]))
    assert not list(_triplets(parts + [(20, 25, 13, 3)]))


@pytest.mark.parametrize(
    ("size", "dark", "border"),
    [(8, False, False), (12, True, False), (20, False, True), (26, True, True)],
)
def test_shape_ranking(engine, size, dark, border):
    image = canvas(size, dark, border)
    before = image.copy()
    items = engine(image)
    for i, query in enumerate(
        ("нажми крестик", "плюс", "menu", "свернуть окно", "три точки", "maximize")
    ):
        ranked = engine.rank(query, items)
        assert len(ranked) == len(items)
        top = ranked[0][1]
        assert abs(top.point[0] - (29 + 53 * i)) <= 3, (query, top)
        assert abs(top.point[1] - 42) <= 3
    np.testing.assert_array_equal(image, before)


def test_equal_luminance_color(engine):
    image = np.full((80, 90, 3), 170, np.uint8)
    color = (30, 202, 160)
    cv2.line(image, (36, 29), (50, 43), color, 2)
    cv2.line(image, (36, 43), (50, 29), color, 2)
    assert np.ptp(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)) < 2
    item = engine.rank("close", engine(image))[0][1]
    assert item.label == "close"
    assert abs(item.point[0] - 43) < 2 and abs(item.point[1] - 36) < 2


def test_descriptor_across_polarity_and_size(engine):
    boxes = [(8, 21, 50, 63), (61, 21, 103, 63), (114, 21, 156, 63)]
    a = engine.describe(canvas(14), boxes)
    b = engine.describe(255 - canvas(14), boxes)
    c = engine.describe(canvas(22, dark=True), boxes)
    for i, item in enumerate(a):
        assert item.descriptor.shape == (384,)
        assert item.descriptor.dtype == np.float32
        assert not item.descriptor.flags.writeable
        assert item.similarity(b[i]) > 0.99
        assert max(range(len(c)), key=lambda j: item.similarity(c[j])) == i
        assert 0 <= item.similarity(c[i]) <= 1
        assert item.similarity(c[i]) == pytest.approx(c[i].similarity(item), abs=1.0e-6)


def test_scores_limits_and_normalization(engine):
    image = canvas()
    items = engine(image)
    assert len(items) >= 5 and engine(image, limit=0) == []
    assert [v.point for v in engine(image, limit=2)] == [v.point for v in items[:2]]
    for item in items:
        left, top, right, bottom = item.box
        assert 0 <= left < right <= 1 and 0 <= top < bottom <= 1
        assert len(item.labels) == 7
        scores = [v for _, v in item.labels]
        assert sorted(scores, reverse=True) == scores
        assert 0 <= sum(scores) <= 1.000001 and 0 <= item.conf <= 1
        if item.label == "other":
            assert item.conf == 0
        else:
            assert item.labels[0] == (item.label, item.conf)


def test_blank_and_malformed(engine):
    image = np.full((16, 32, 3), 161, np.uint8)
    assert engine(image) == [] and engine.describe(image, []) == []
    empty = engine.describe(image, [(0, 0, 31, 16)])[0]
    assert empty.label == "other" and empty.similarity(empty) == 0
    assert engine.rank("anything", []) == []
    for box in ((-1, 0, 5, 5), (3, 4, 3, 9), (0, 0, 2, 17)):
        with pytest.raises(ValueError):
            engine.describe(image, [box])
    with pytest.raises(ValueError):
        engine(image[:, :, 0])
    with pytest.raises(ValueError):
        engine(image.astype(np.float32))


def test_explicit_direction_and_aliases():
    words, sides = _intent("Нажми на лупу слева")
    assert "left" in sides and words["search"] == 1.0
    assert _intent("left arrow")[1] == set()
    assert _intent("новая вкладка")[0]["new"] > 0.8


def test_duplicate_descriptors_share_one_forward_pass():
    class Probe:
        def __init__(self):
            self.sizes = []

        def run(self, _outputs, feed):
            n = len(feed["pixels"])
            self.sizes.append(n)
            return np.zeros((n, len(NAMES)), np.float32), np.ones((n, 128), np.float32)

    net = Probe()
    crop = ink(cv2.cvtColor(canvas()[:, :50], cv2.COLOR_BGR2GRAY))
    p, desc = _describe_pixels(net, [crop, crop.copy(), crop])
    assert net.sizes == [1]
    np.testing.assert_array_equal(p[0], p[1])
    np.testing.assert_array_equal(desc[0], desc[2])
    _describe_pixels(net, [crop])
    assert net.sizes == [1, 1]
