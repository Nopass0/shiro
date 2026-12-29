"""Сверка полей количества и отказ до команды ввода."""

import random
from dataclasses import replace

import numpy as np
import pytest

from bench.office_counts_native import MODES_COUNTING, sample
from integrations.office.counts import Guard, Inspect, Item, consensus, expected, name
from integrations.office.digits import Digits, segment


def test_synthetic_targets_are_independent_of_recognition():
    rng = random.Random(272118)
    for _ in range(16):
        for n, kind in enumerate(MODES_COUNTING):
            source, display, phrase, wanted = sample(rng, n)
            selected = expected(dict(source), phrase)
            if kind in ("modified", "missing", "conflict"):
                assert [str(v) for _, v in source] != display
                assert selected and not wanted
            elif kind == "tie":
                assert selected is None and not wanted
            else:
                assert sorted(selected) == sorted(wanted)
                assert [str(v) for _, v in source] == display


DATA = [("Продажи", 48), ("Покупки", 33), ("Задачи", 48), ("План", 355)]
QUERY = "Итоги шт ровно 48"
MATCH = tuple(
    Item(label, value, value == 48, False, 42, 25 + i * 40, 0.99)
    for i, (label, value) in enumerate(DATA)
)


def test_first_move_repeats_only_after_a_visible_reset_then_completes():
    g = Guard(DATA, QUERY)
    step = g.next(MATCH)
    assert (step.state, step.x, step.y) == ("click", 42, 25)
    # Переместим первую строку в конец, меняются и центр, и порядок.
    changed = MATCH[1:] + (replace(MATCH[0], x=150, y=208),)
    step = g.next(changed)
    assert (step.state, step.x, step.y) == ("click", 150, 208)
    changed = (*changed[:-1], replace(changed[-1], checked=True))
    step = g.next(changed)
    assert (step.state, step.label, step.checked) == ("click", "Задачи", 1)
    step = g.next([replace(row, checked=row.selected) for row in changed])
    assert (step.state, step.checked) == ("done", 2)
    assert g.next(MATCH).state == "closed"


@pytest.mark.parametrize(
    "field",
    [
        {"number": 34},
        {"label": "Продавцы"},
        {"confidence": 0.5},
        {"selected": True},
        {"confidence": float("nan")},
        {"checked": True},
        {"x": 42, "y": 25},
        {"number": True},
        {"x": -1},
        {"checked": None},
    ],
)
def test_even_non_target_changes_must_block_all_input(field):
    g = Guard(DATA, QUERY)
    doubtful = list(MATCH)
    doubtful[1] = replace(doubtful[1], **field)
    assert g.next(doubtful).state not in ("click", "done")
    assert g.next(MATCH).state == "closed"


def test_conflicting_sources_and_blank_or_duplicate_labels():
    assert name("План 1") == name("") == ""
    assert name("День") == name("дeнь")
    for rows in [
        DATA[:2],
        DATA + [DATA[0]],
        DATA + [("Задачи", 23)],
        DATA + [("Товары", None)],
        DATA + [("Почта", -1)],
        DATA + [("Почта", 1.5)],
    ]:
        assert Guard(rows, QUERY).next(MATCH).state != "click"
    for question in [
        "Итоги ₽ ровно 48",
        "Итоги шт наибольшие 2",
        "Итоги шт выше 400",
        "Итоги шт больше 1.25",
        "Итоги шт минимум 1",
    ]:
        assert Guard(DATA, question).next(MATCH).state != "click"
    assert Guard(DATA, QUERY).next(MATCH[1:]).state == "incomplete"
    assert Guard(DATA, QUERY).next(()).state == "uncertain"


def test_two_failed_tries_stop_and_wrong_check_blocks_further_motion():
    g = Guard(DATA, QUERY)
    assert g.next(MATCH).state == "click"
    assert g.next(MATCH).state == "click"
    assert g.next(MATCH).state == "stalled"
    g = Guard(DATA, QUERY)
    assert g.next(MATCH).state == "click"
    assert (
        g.next([replace(row, checked=i == 1) for i, row in enumerate(MATCH)]).state
        == "unexpected"
    )


def test_consensus_rejects_low_certainty_and_conflicting_words():
    p = np.eye(10)[[3, 5, 8]]
    assert consensus(p, [("358", 0.99)] * 3).text == "358"
    assert consensus(p, [("353", 0.99)] * 3) is None
    assert consensus(p * 0.8, [("358", 0.99)] * 3) is None
    assert consensus(p, [("358", 0.99), ("353", 0.99), None]) is None
    assert consensus(None, [("358", 0.99), ("358", 0.99), None]) is None
    assert consensus(None, [("358", 0.99)] * 3).text == "358"
    assert consensus(None, [("", 1)] * 3) is None


def test_digits_are_real_finite_weights_and_dont_accept_missing_patches():
    model = Digits()
    assert model.w.size > 12000 and np.any(model.w)
    blank = np.full((18, 52), 255, np.uint8)
    assert not segment(blank, (1, 1, 51, 16))
    assert model.read(blank, [(1, 1, 51, 16), None]) == [None, None]


def test_number_cache_is_bound_to_exact_pixels(monkeypatch):
    class Fake:
        class address:
            class ocr:
                net = None

    inspected = Inspect(Fake(), None)
    called = []

    def reader(_, __, gray, boxes):
        called.append(len(boxes))
        return [1] * len(boxes)

    monkeypatch.setattr("integrations.office.counts.read", reader)
    frame = np.zeros((40, 100), np.uint8)
    boxes = [(0, 0, 80, 12), (0, 20, 80, 32)]
    assert inspected.extract(frame, boxes) == [1, 1]
    assert called == [1]
    assert inspected.extract(frame, boxes) == [1, 1]
    assert called == [1]
    frame[3, 5] = 1
    assert inspected.extract(frame, boxes) == [1, 1]
    assert called == [1, 1]
    inspected.clear()
    assert inspected.extract(frame, boxes) == [1, 1]
    assert called == [1, 1, 2]


def test_stable_pair_required_after_redraw():
    from bench.office_counts_native import confirm_current

    class InspectFresh:
        calls = 0

        def inspect(self, image, command):
            self.calls += 1
            assert command == QUERY
            return MATCH if image[0, 0, 0] == 1 else ()

    src = np.zeros((4, 4, 3), np.uint8)
    other = src.copy()
    other[0, 0, 0] = 1
    reader = InspectFresh()

    def run(*images):
        frames = iter(images)

        def send(op):
            assert op == "refresh"
            return next(frames)

        return confirm_current(src, MATCH, reader, send, QUERY)

    ok, image, change = run(src)
    assert ok and image is src and change is None and reader.calls == 0
    ok, image, change = run(other, other.copy())
    assert ok and image is other and change["stable"] and reader.calls == 1
    ok, image, change = run(other, src)
    assert not ok and image is src and change["same_proposal"] and reader.calls == 2
    ok, image, change = run(other * 2)
    assert not ok and image is src and not change["same_proposal"] and reader.calls == 3


def test_caption_cache_moves_only_photometrically_identical_text():
    from integrations.office.choices import CaptionCache

    class OCR:
        calls = 0

        def labels(self, image, boxes, cancel):
            self.calls += 1
            return [(str(image[y, x]), 0.99) for x, y, r, b in boxes]

    cache = CaptionCache(None)
    cache.ocr = OCR()
    frame = np.zeros((30, 60), np.uint8)
    frame[10:] = 1
    boxes = [(0, 0, 15, 10), (0, 10, 15, 20)]
    a = cache.labels(frame, boxes, None)
    assert cache.labels(frame, boxes[::-1], None) == a[::-1] and cache.ocr.calls == 1
    frame[22, 7] = 99
    assert cache.labels(frame, boxes, None) == a and cache.ocr.calls == 1
    frame[10, 0] = 0
    assert cache.labels(frame, boxes, None) != a and cache.ocr.calls == 2
    cache.clear()
    cache.labels(frame, boxes, None)
    assert cache.ocr.calls == 3


@pytest.mark.parametrize(
    ("probs", "views", "bad", "ok"),
    [
        (0.999, [("8048", 0.98), ("6048", 0.82)], "", True),
        (0.999, [("8048", 0.98), ("6048", 0.90)], "", False),
        (0.999, [("8048", 0.94)], "", False),
        (0.999, [("8048", 0.98)], "glyph", False),
        (0.999, [("8048", 0.98)], "word", False),
        (0.999, [("8048", 0.98)], "confidence", False),
        (0.93, [("8048", 0.98)], "", False),
    ],
)
def test_recheck_requires_whole_and_all_glyphs(monkeypatch, probs, views, bad, ok):
    from integrations.office.counts import split_check

    def read(net, gray, boxes, h):
        if len(boxes) == 1:
            return [("6048" if bad == "word" and h == 18 else "8048", 0.99)]
        return [
            (
                "6" if bad == "glyph" and h == 21 and ch == "8" else ch,
                0.86 if bad == "confidence" and h == 17 else 0.99,
            )
            for ch in "8048"
        ]

    monkeypatch.setattr("integrations.office.amounts.read_batch", read)
    patch = np.full((14, 34), 255, np.uint8)
    parts = [np.arange(i, i + 6) for i in range(2, 30, 8)]
    glyphs = np.eye(10)[[8, 0, 4, 8]] * probs
    value = split_check(None, patch, parts, glyphs, views)
    if ok:
        assert value and value.text == "8048" and value.votes == 4
    else:
        assert value is None
