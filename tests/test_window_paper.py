"""One-page reading from a fixed development capture in Wine."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from bench.window_paper import LOCK, failures, frozen
from shira.camera import Cancelled
from shira.panel import UNIT
from shira.window_paper import WindowPaper, adjacent_tokens, amount, whole_values

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def reader():
    return WindowPaper(ROOT / "models")


@pytest.fixture(scope="module")
def frame():
    path = ROOT / "data/window-paper/dev0.png"
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def test_evaluation_protocol():
    assert len(frozen()) == 64
    lock = json.loads(LOCK.read_text(encoding="utf8"))
    assert lock["pages"] == {"dev": 12, "test": 24}
    assert lock["projection_seeds"]["dev"] != lock["projection_seeds"]["test"]
    report = json.loads(
        (ROOT / "reports/window-paper-dev.json").read_text(encoding="utf8")
    )
    assert failures(report) == []
    report["metrics"]["paper/auto"]["amount"]["inside"] = 0
    report["replay"]["raw"]["all"]["passed"] = 0
    assert failures(report) == ["raw/events", "auto/amount"]


@pytest.mark.parametrize(
    "malformed",
    [
        "1 2,00",
        "1 123,0",
        "14 12,00",
        "7.00%",
        "₽ 72.00",
        "123х",
        "4,,5",
        "+1.2",
        "1,23.45",
        "1,2.34",
        "2 32 111,00",
    ],
)
def test_amount_rejects_bad_grouping_and_unknown_units(malformed):
    assert amount(malformed) is None


def test_amount_value_never_uses_floating_point():
    assert amount("-1\u202f240,50 ₽") == amount("-1240.50₽") == ("-", "1240", "50", "₽")
    assert amount("1 240,50") != amount("+1 240,50")
    assert amount("1 240,50 ₽") != amount("1 240,50 $")
    assert amount("1 240,50 ₽") != amount("1 240,50")
    assert amount("9876543210987654321.99") != amount("9876543210987654321.98")


def test_discard_suffix_and_conflicting_readings():
    first = (0.1, 0.2, 0.3, 0.27, "1 482,00", 0.94)
    part = (0.146, 0.2, 0.3, 0.27, "482,00", 0.99)
    near = (0.1, 0.31, 0.3, 0.38, "482,00", 0.98)
    assert whole_values([first, part, near]) == [first, near]
    conflict = (*first[:4], "1 482,01", 0.95)
    assert whole_values([first, conflict, near]) == [near]


def test_words_on_a_single_row_only():
    word = (0.1, 0.2, 0.2, 0.25, "Дело", 0.94)
    code = (0.207, 0.2, 0.35, 0.25, "149-Б", 0.99)
    column = (0.25, 0.2, 0.35, 0.25, "149-Б", 0.99)
    line = (0.207, 0.26, 0.35, 0.31, "149-Б", 0.99)
    amount = (0.207, 0.2, 0.35, 0.25, "123,00", 0.99)
    assert adjacent_tokens([word, code, column, line, amount], 1000, 500) == [
        (0.1, 0.2, 0.35, 0.25, "Дело 149-Б", 0.94)
    ]


def test_named_controls_independent_of_requests(reader, frame):
    reqs = [
        ("amount", "1 482,00"),
        ("text", "Дело 837-Б"),
        ("edit", "Редактор"),
        ("select", "Версия"),
        ("check", "Оставить пометки"),
        ("radio", "Плакат"),
        ("button", "К эскизу"),
    ]
    before = hashlib.sha256(frame).hexdigest()
    hits = reader.locate(frame, reqs)
    boxes = [
        (243, 242, 363, 271),
        (34, 208, 198, 237),
        (586, 211, 942, 239),
        (923, 115, 940, 138),
        (401, 334, 661, 364),
        (671, 334, 931, 364),
        (401, 407, 659, 446),
    ]
    for hit, (l, t, r, b) in zip(hits, boxes, strict=True):
        assert hit is not None
        x, y = hit.point
        assert l <= x < r and t <= y < b
        assert hit.text and 0.68 <= hit.confidence <= 1
    assert hits[4].checked is False and hits[5].checked is True
    assert reader.locate(frame, reqs[::-1]) == hits[::-1]
    assert reader.locate(frame, [reqs[0]]) == [hits[0]]
    assert reader.locate(frame, [reqs[4]]) == [hits[4]]
    assert hashlib.sha256(frame).hexdigest() == before


def test_close_but_wrong_requests_and_duplicate_frames(reader, frame):
    misses = [
        ("amount", "482,00"),
        ("amount", "1 482,01"),
        ("amount", "1 482,00 ₽"),
        ("amount", "-1 482,00"),
        ("text", "Дело 837-А"),
        ("edit", "Редактора"),
        ("edit", "Редактор 1"),
        ("button", "Редактор"),
        ("check", "Плакат"),
        ("select", "Редактор"),
        ("edit", "Версия"),
        ("text", "Локальная копия"),
    ]
    assert reader.locate(frame, misses) == [None] * len(misses)
    twice = np.vstack([frame, frame])
    requests = [
        ("amount", "1248.00"),
        ("check", "Оставить пометки"),
        ("edit", "Редактор"),
    ]
    assert reader.locate(twice, requests) == [None] * len(requests)
    assert reader.locate(np.zeros_like(frame), requests) == [None] * len(requests)


def test_wrong_inputs_and_cancellation(reader, frame):
    valid = [("text", "Дело 837-Б")]
    assert reader.locate(frame, []) == []
    for bad in (
        valid * 97,
        ["button"],
        None,
        "X",
        [(None, "X")],
        [("radio", "")],
        [("a", "b")],
        [("text", 123)],
        [("text", "«x»")],
        [("text", "foo\rbar")],
    ):
        with pytest.raises(ValueError):
            reader.locate(frame, bad)
    with pytest.raises(ValueError):
        reader.locate(frame, valid, quad=UNIT)
    with pytest.raises(ValueError):
        reader.locate(frame[:, :, 0], valid)
    calls = iter(range(100))
    with pytest.raises(Cancelled):
        reader.locate(frame, valid, cancel=lambda: next(calls) >= 3)
    assert reader.locate(frame, valid)[0] is not None


def test_projection_returns_image_coordinates(reader, frame):
    corners = np.float32([[201, 83], [1430, 123], [1475, 863], [128, 795]])
    extent = np.float32(frame.shape[1::-1]) - 1
    mat = cv2.getPerspectiveTransform(UNIT * extent, corners)
    pic = cv2.warpPerspective(frame, mat, (1620, 920))
    quad = corners / (np.float32(pic.shape[1::-1]) - 1)
    amount_hit, button = reader.locate(
        pic, [("amount", "1 284,00"), ("button", "Уточнить")], photo=True, quad=quad
    )
    for hit, p in ((amount_hit, (332, 223)), (button, (800, 426))):
        assert hit is not None
        expected = cv2.perspectiveTransform(np.float32([[p]]), mat)[0, 0]
        assert np.linalg.norm(expected - hit.point) < 8
