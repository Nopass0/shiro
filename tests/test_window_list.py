"""No desktop needed. Paint tabular glyphs and test just-in-time verification."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from bench.window_list import MODES, aggregate, failures, plans, selected
from shira.camera import Cancelled
from shira.window_list import (
    Alphabet,
    Layout,
    ListSearch,
    Selection,
    Unclear,
    key,
    overlap,
    signature,
)


class Reader:
    """Controlled OCR. It sees only the same raster and requested box."""

    def __init__(self):
        self.suffix = None

    def _read(self, gray, boxes, cancel, *, height=22):
        result = []
        for x, y, r, b in boxes:
            digits = "".join(str(int(gray[y + 8, 65 + 10 * j]) // 8) for j in range(5))
            if x < 2:
                result.append(("Item " + digits, 0.99))
            else:
                result.append((self.suffix or digits, 0.99))
        return result

    def read_all(self, gray, boxes, cancel):
        return self._read(gray, boxes, cancel)


def engine():
    candidate = object.__new__(ListSearch)
    candidate.reader = Reader()
    candidate.reuse = True
    return candidate


def cases(*, duplicate=False, missing=False):
    values = [str(10000 + (i * 31337) % 90000) for i in range(41)]
    target = "Item " + values[17]
    if duplicate:
        values[-3] = values[17]
    if missing:
        target = "Item 00000"

    def page(start):
        h = 24 + 20 * 13
        image = np.full((h, 357, 3), 255, np.uint8)
        image[:24] = 229
        for i, text in enumerate(values[start : start + 13]):
            y = 24 + i * 20 + 4
            image[y : y + 12, 7:54] = 26
            for j, letter in enumerate(text):
                x = 61 + j * 10
                image[y : y + 12, x : x + 8] = 8 * int(letter)
            image[y : y + 12, 184:212] = 32
            image[y : y + 10, 266:277] = start + i
        return image

    return [page(i) for i in (0, 8, 16, 24, 28)], target


class Moves:
    def __init__(self, images):
        self.images = images
        self.index = 0
        self.history = []

    def __call__(self, command):
        self.history.append(command)
        self.index = {
            "top": 0,
            "down": min(self.index + 1, len(self.images) - 1),
            "bottom": len(self.images) - 1,
        }[command]
        return self.images[self.index].copy()


def test_choose_only_after_complete_scan_and_replay():
    images, target = cases()
    model = engine()
    move = Moves(images)
    hit = model.locate(images[0], target, move)
    assert move.history == ["top", *["down"] * 5, "bottom", "top", "down"]
    assert hit is not None and hit.current(images[1])
    assert hit.box[1] <= 24 + 20 * 9 + 10 < hit.box[3]
    assert model.stats.rows == 41 and model.stats.cache_hits >= 24
    modified = images[1].copy()
    modified[0, 0] = 91
    assert not hit.current(modified)
    assert not hit.current(images[0])


@pytest.mark.parametrize(
    ("mode", "reason"), [("duplicate", "ambiguous"), ("missing", "absent")]
)
def test_late_duplicate_and_missing(mode, reason):
    images, target = cases(**{mode: True})
    model = engine()
    move = Moves(images)
    assert model.locate(images[0], target, move) is None
    assert model.stats.reason == reason
    assert move.history[-1] == "bottom"


@pytest.mark.parametrize(
    "fault", ["jump", "top", "header", "size", "end", "changed", "replay"]
)
def test_partial_and_changing_frames_decline(fault):
    images, target = cases()
    model = engine()
    path = Moves(images)

    def move(command):
        frame = path(command)
        replay = path.history.count("top") == 2
        if fault == "jump" and len(path.history) == 2:
            return images[3]
        if fault == "top" and len(path.history) == 1:
            return images[1]
        if fault == "header" and len(path.history) == 2:
            frame[1, 1] = 0
        if fault == "size":
            return frame[:-2]
        if fault == "end" and command == "bottom":
            return images[0]
        if fault == "changed" and command == "top" and replay:
            frame[64, 60] ^= 1
        if fault == "replay" and command == "down" and replay:
            frame[72, 60] ^= 1
        return frame

    assert model.locate(images[0], target, move) is None
    assert model.stats.reason not in ("absent", "ambiguous", "unique", "unread")


def test_cancel_or_invalid_question_no_unexpected_scroll():
    images, target = cases()
    model = engine()
    path = Moves(images)
    for bad in (
        "?",
        None,
        "Item",
        "Item 111+",
        "Item 1",
        "Item 123.00",
        "Item ١٢٣",
        "Item 00000000000",
    ):
        assert model.locate(images[0], bad, path) is None
    assert not path.history
    assert key(" Заказ 0064 ") == ("заказ", "0064")
    with pytest.raises(Cancelled):
        model.locate(images[0], target, path, lambda: len(path.history) >= 2)
    assert path.history == ["top", "down"]
    path = Moves(images)
    model.reader.suffix = "00000"
    assert model.locate(images[0], target, path) is None
    assert model.stats.reason == "unconfirmed"


def test_disallow_ambiguous_motion_or_insufficient_frame():
    for a, b in [((1, 2, 3), (3, 4, 5)), ((1, 1, 1, 1), (1, 1, 1, 1))]:
        with pytest.raises(Unclear):
            overlap(a, b)
    assert overlap((1, 2, 3, 4), (3, 4, 5, 6)) == 2
    with pytest.raises(Unclear):
        Layout.infer(np.full((400, 300), 255, np.uint8), 5)
    model = engine()
    assert model.locate(np.zeros((180, 280), np.uint8), "Наказ 1414", None) is None


def test_glyph_votes_can_never_relabel_contradiction_silently():
    class Mock:
        text = "Item 94272"

        def read_all(self, gray, boxes, cancel):
            return [(self.text, 0.98) for _ in boxes]

    reader = Mock()
    table = Alphabet(reader, lambda: False)
    layout = Layout(20, 20, 8, 20, 85, 145, 12, 5)
    ids = [0, 1, 2]
    glyphs = ("name", 9, 4, 2, 7, 2)
    table.learn(None, layout, ids, [glyphs] * 3)
    assert table.decode(glyphs) == ("item", "94272")
    reader.text = "Item 94292"
    with pytest.raises(Unclear):
        table.learn(None, layout, ids, [glyphs] * 3)


def test_fixture_confirmation_and_failure_gate():
    before = np.full((440, 540, 3), 255, np.uint8)
    point = Selection(70, 190, (1, 180, 152, 203), signature(before))
    after = before.copy()
    after[181:203, :497] = (230, 153, 65)
    assert selected(before, after, point)
    assert not selected(before, before, point)
    assert not selected(before, np.full_like(before, 0), point)
    assert not selected(before, np.roll(after, 43, 0), point)
    assert not selected(before, after, None)
    cases = list(plans("test"))
    assert Counter(MODES[mode] for _, _, mode in cases) == {
        "unique": 17,
        "absent": 4,
        "duplicate": 4,
        "changed": 4,
    }
    assert cases[-1][1] == 1024
    result = {"trials": []}
    for mode in ("all", "reuse"):
        for name in MODES:
            result["trials"].append(
                {
                    "method": mode,
                    "case": name,
                    "ack": "skip",
                    "ok": True,
                    "rows_expected": 130,
                    "rows": 130,
                    "reads": 13,
                    "cache_hits": 117,
                    "moves": 10,
                    "replay": 1,
                    "ms": 8.0,
                    "model_ms": 3.0,
                    "movement_ms": 5.0,
                }
            )
    assert aggregate(result["trials"])["reuse"]["reads"] == 52
    assert not failures(result)
    result["trials"][1]["ack"] = "wrong"
    assert failures(result)
