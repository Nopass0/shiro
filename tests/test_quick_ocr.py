"""Synthetic, offline regressions for the one-thread reader and rolling index."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import shira.quick_ocr as q
from shira.camera import Cancelled
from shira.printnet import ALPHABET, crop, greedy, lines

cv2.setNumThreads(1)


def test_preparation_matches_full_width_reference():
    rng = np.random.default_rng(784)
    for width, height in ((7, 5), (20, 20), (83, 18), (129, 43), (400, 20), (44, 19)):
        for i in range(7):
            gray = rng.integers(0, 256, (height, width), dtype=np.uint8)
            if i == 1:
                gray[:] = 121
            if i == 2:
                gray[:2] = 0
                gray[-2:] = 255
            box = (0, 0, width, height)
            ref = crop(gray, box)
            ink = q.prepare(gray, box)
            actual = np.zeros((32, 192), dtype=np.uint8)
            if ink is not None:
                h, w = ink.shape
                top = (32 - h) // 2
                actual[top : top + h, 5 : 5 + w] = ink
            np.testing.assert_array_equal(actual, ref)


def test_sparse_decoding_matches_greedy():
    rng = np.random.default_rng(887)
    logits = rng.normal(size=(7, 48, len(ALPHABET) + 1)).astype(np.float32)
    logits[0, :, 0] = 30
    logits[1, :, 4] = 30
    logits[1, 4:10, 0] = 40
    logits[2, :, 1:] = 0
    logits[2, :, 0] = 1
    snapshot = logits.copy()
    softmax = np.exp(logits - logits.max(2, keepdims=True))
    reference = greedy(softmax / softmax.sum(2, keepdims=True))
    actual = q.decode(logits)
    assert [v for v, _ in actual] == [v for v, _ in reference]
    np.testing.assert_allclose(
        [p for _, p in actual], [p for _, p in reference], atol=2e-6
    )
    np.testing.assert_array_equal(logits, snapshot)
    assert actual[0] == ("", 0.0)
    assert actual[1][0] == "dd"


@pytest.mark.parametrize("invert", [False, True])
def test_no_colon_without_two_visible_dots(invert):
    ink, bg = (255, 0) if invert else (0, 255)
    image = np.full((18, 120), bg, np.uint8)
    value = "12 марта 1045"
    assert q.clock_punctuation(value, image) == value
    image[5:7, 98:100] = ink
    assert q.clock_punctuation(value, image) == value
    image[11:13, 98:100] = ink
    assert q.clock_punctuation(value, image) == "12 марта 10:45"
    image[11:15, 76:78] = ink
    assert q.clock_punctuation("от 12марта 10 45", image) == "от 12 марта, 10:45"
    for wrong in (
        "1 марта 32 45",
        "12 марта 10 75",
        "12 марто 10 45",
        "12 марта 1 45",
        "12 марта 10 145",
        "12 03 10 45",
    ):
        assert q.clock_punctuation(wrong, image) == wrong


class Pixels:
    def __init__(self):
        self.lengths = []

    def read(self, gray, boxes):
        self.lengths.append(len(boxes))
        return [(str(int(gray[y:b, x:r].mean())), 0.99) for x, y, r, b in boxes]


def test_rolling_cache_never_reuses_old_geometry(monkeypatch):
    reader = Pixels()
    ix = q.QuickIndex(reader)

    def detect(gray, limit):
        y, x = np.nonzero(gray)
        return [(int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1))]

    monkeypatch.setattr(q, "lines", detect)
    frame = np.zeros((40, 100, 3), np.uint8)
    frame[2:10, 3:29] = 125
    first = ix(frame)
    assert first == [(0.03, 0.05, 0.29, 0.25, "125", 0.99)]
    first.clear()
    assert ix(frame)[0][4] == "125"
    assert ix.read_count == 0
    rolled = np.roll(frame, 23, axis=1)
    assert ix(rolled) == [(0.26, 0.05, 0.52, 0.25, "125", 0.99)]
    assert ix.read_count == 0
    rolled[2:10, 26:52] = 200
    assert ix(rolled)[0][4] == "200"
    assert ix.read_count == 1
    assert reader.lengths == [1, 1]
    assert ix(frame)[0][4] == "125"
    assert ix.read_count == 0
    assert all(isinstance(k[1], bytes) and len(k[1]) == 32 for k in ix.cache)
    ix.clear()
    assert not ix.cache and not ix.complete and ix.last is None
    assert ix(frame) and ix.read_count == 1


def test_history_ttl_and_limit(monkeypatch):
    clock = [20.0]
    monkeypatch.setattr(q, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(q, "lines", lambda gray, n: [(1, 1, 4, 4), (5, 1, 8, 4)][:n])
    frame = np.full((10, 10, 3), 222, np.uint8)
    reader = Pixels()
    ix = q.QuickIndex(reader, history=1, limit=1, ttl=3.0)
    ix(frame)
    assert not ix.complete
    frame[9, 9] = 0
    ix(frame)
    assert ix.read_count == 0
    clock[0] += 4
    ix(frame)
    assert ix.read_count == 1
    frame[1:4, 1:4] = 145
    ix(frame)
    assert len(ix.cache) == 1
    frame[1:4, 1:4] = 222
    ix(frame)
    assert ix.read_count == 1
    ix.limit = 2
    ix(frame)
    assert ix.complete and len(ix(frame)) == 2
    assert len(ix.cache) == 1


def test_cancel_never_publishes_half_a_frame(monkeypatch):
    reader = Pixels()
    ix = q.QuickIndex(reader)
    monkeypatch.setattr(q, "lines", lambda gray, n: [(0, 0, 5, 5)])
    screen = np.full((10, 10, 3), 111, np.uint8)
    previous = ix(screen)
    changed = np.full_like(screen, 44)
    stops = iter([False, False, False, True])
    with pytest.raises(Cancelled):
        ix(changed, lambda: next(stops))
    assert ix(screen) == previous
    assert ix.read_count == 0
    with pytest.raises(Cancelled):
        ix(screen, lambda: True)
    assert ix(changed)[0][4] == "44"


def test_long_lines_append_without_displacing_original_boxes():
    image = np.full((170, 780), 255, np.uint8)
    cv2.putText(
        image, "Menu 178", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1, cv2.LINE_AA
    )
    cv2.putText(
        image, "Test two", (180, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1, cv2.LINE_AA
    )
    # Each group has a five-pixel space; internal letter gaps are one pixel.
    for offset in range(20, 680, 46):
        for x in range(offset, offset + 38, 6):
            image[100:115, x : x + 3] = 0
            image[110:112, x : x + 5] = 0
    original = lines(image, 221)
    extra = q.detailed_lines(image, 221)
    assert original
    assert extra[: len(original)] == original
    assert len(extra) > len(original)
    assert q.detailed_lines(image, len(original)) == original
    for x, y, r, b in extra:
        assert 0 <= x < r <= image.shape[1]
        assert 0 <= y < b <= image.shape[0]


@pytest.mark.parametrize("name", ["display", "glyph_check"])
def test_variable_width_keeps_192_logits(name):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    path = Path("models") / (name + ".onnx")
    if not path.is_file():
        pytest.skip("The local OCR weights are optional in source checkouts")
    from bench.quick_ocr import dynamic

    fixed = q.QuickReader(path)
    flex = q.QuickReader(dynamic(path))
    assert not fixed.dynamic and flex.dynamic
    rng = np.random.default_rng(440)
    gray = rng.random((4, 1, 32, 192), dtype=np.float32)
    ref = fixed.net.run(None, {"ink": gray})[0]
    changed = flex.net.run(None, {"ink": gray})[0]
    np.testing.assert_allclose(changed, ref, atol=1e-4, rtol=1e-5)
    short = flex.net.run(None, {"ink": gray[:, :, :, :48]})[0]
    assert short.shape == (4, 12, len(ALPHABET) + 1)
    assert fixed.net.get_session_options().intra_op_num_threads == 1
    assert fixed.net.get_session_options().inter_op_num_threads == 1
    sample = np.zeros((48, 180), np.uint8)
    cv2.putText(sample, "13 537", (3, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
    boxes = [(0, 0, 85, 34), (89, 0, 170, 34)]
    assert flex.read(sample, boxes)[1] == ("", 0.0)
    assert fixed.read(sample, []) == []


def test_metric_preserves_space_punctuation_and_location():
    from bench.quick_ocr import quantify

    screen = np.zeros((100, 200, 3), np.uint8)
    truth = {
        "words": [
            (2, 3, 25, 19, "отчёт"),
            (42, 3, 55, 19, "12"),
            (60, 3, 119, 19, "марта"),
        ],
        "dates": [(42, 3, 190, 19, "12 марта 10:45")],
        "fields": [],
    }
    guesses = [
        (0, 0, 0.2, 0.2, "отчет", 0.9),
        (0.2, 0, 1, 0.2, "12 марта 10 45", 0.9),
        (0, 0.3, 1, 0.6, "отчёт 12 марта 10:45", 0.99),
    ]
    summary, _ = quantify(screen, guesses, truth)
    assert summary["russian_ok"] == 1
    assert summary["ru_e_ok"] == 2
    assert summary["date_ok"] == 0
    assert summary["date_fields_ok"] == 1
    assert summary["number_ok"] == 1
    assert summary["word_ok"] == 2
    changed, _ = quantify(screen, [(0.2, 0, 1, 0.2, "112 марта 10:45", 0.95)], truth)
    assert changed["date_ok"] == 0
    assert changed["date_fields_ok"] == 0
    assert changed["number_ok"] == 0


def test_bounded_history_keeps_repeated_boxes_in_current_positions(monkeypatch):
    monkeypatch.setattr(q, "lines", lambda _gray, _n: [(0, 0, 4, 4), (10, 3, 14, 7)])
    index = q.QuickIndex(Pixels(), history=3, limit=2)
    for color in range(12):
        image = np.full((20, 20, 3), color, np.uint8)
        image[3:7, 10:14] = 100 + color
        output = index(image)
        assert [s for *_, s, _ in output] == [str(color), str(100 + color)]
        assert len(index.cache) <= index.limit * index.history
    image = np.full((20, 20, 3), 10, np.uint8)
    image[3:7, 10:14] = 110
    index(image)
    assert index.read_count == 0
    image.fill(2)
    image[3:7, 10:14] = 102
    index(image)
    assert index.read_count == 2
