"""Read-only list hints through the real Camera worker on synthetic Win32 pixel data."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from shira.camera import Camera, Cancelled
from shira.window_row import MAX_PROPOSALS, VisibleRow, fields

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data/window-row"


def pixels(name):
    manifest = json.loads((ROOT / "reports/window-list-origin.json").read_text("utf8"))
    raw = (SAMPLES / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest["sha256"][name]
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def packet(frame, query, stream=790):
    h, w = frame.shape[:2]
    return {
        "op": "watch",
        "width": w,
        "height": h,
        "target": f"На форме строка «{query}»",
        "hint": True,
        "stream": stream,
        "rgb": base64.b64encode(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).decode("ascii"),
    }


def locate(camera, frame, label, stream=790):
    result = camera.inspect(packet(frame, label, stream))
    assert result["hint"] and not result["safe"] and not result["unique"]
    assert "action" not in result and camera.watcher.pointer is None
    assert camera.watcher.paper is None
    if not result["found"]:
        return None
    assert result["source"] == "list-row" and result["label"] == label
    assert result["confidence"] >= 0.9
    return [
        round(z * n)
        for z, n in zip(result["bbox"], frame.shape[1::-1] * 2, strict=True)
    ]


@pytest.mark.parametrize(
    ("name", "label", "point"),
    [
        ("case-06-start.png", "Резерв 54527", (65, 111)),
        ("case-10-start.png", "Резерв 64164", (65, 44)),
        ("case-05-before.png", "Report 44456", (63, 270)),
        ("case-28-before.png", "Заявка 17781", (67, 232)),
    ],
)
@pytest.mark.parametrize(("top", "pad"), [(0, 0), (26, 3), (44, 12)])
def test_visible_row_at_two_scales_and_languages(name, label, point, top, pad):
    screen = cv2.copyMakeBorder(
        pixels(name), top, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    camera = Camera(None, ROOT / "models")
    where = locate(camera, screen, label)
    assert where is not None
    x, y = point
    l, t, r, b = where
    assert l <= x + pad < r and t <= y + top < b
    assert where == locate(camera, screen, label)


def test_moving_duplicate_and_disappearing_rows():
    frame = pixels("case-06-start.png")
    q = "Резерв 54527"
    camera = Camera(None, ROOT / "models")
    original = locate(camera, frame, q)
    shifted = frame.copy()
    shifted[95:129], shifted[245:279] = frame[245:279], frame[95:129]
    moved = locate(camera, shifted, q)
    assert original and moved and moved[1] - original[1] == 150
    duplicate = shifted.copy()
    duplicate[95:129] = frame[95:129]
    assert locate(camera, duplicate, q) is None
    assert locate(camera, moved_frame := np.full_like(frame, 252), q) is None
    assert not camera.watcher.index.cache
    assert locate(camera, frame, q) == original
    assert locate(camera, frame, "Резерв 54528") is None
    assert locate(camera, frame, "Разерв 54527") is None
    assert locate(camera, moved_frame, q, 791) is None


def test_no_ink_no_digits_no_click_or_advisor(monkeypatch):
    frame = pixels("case-05-before.png")
    camera = Camera(None, ROOT / "models")
    label = "Report 44456"
    assert locate(camera, frame, label)
    row = camera.watcher.rows
    for q in [
        "Report 4445",
        "Repo 44456",
        "Report 444560",
        "Report 44456.",
        "Report  44456",
        "44456 44456",
        "Repоrt 44456",
    ]:
        assert locate(camera, frame, q) is None
    with pytest.raises(Cancelled):
        row.locate(frame, [], label, lambda: True)
    with pytest.raises(Cancelled):
        camera.inspect(packet(frame, label), lambda: True)

    def forbidden(*args, **kwargs):
        pytest.fail("preview should not run outside a complete permitted hint query")

    monkeypatch.setattr(row, "locate", forbidden)
    camera.watcher.accurate = lambda *args: []
    msg = packet(frame, label)
    msg["hint"] = False
    answer = camera.inspect(msg)
    assert "hint" not in answer and not answer["safe"]
    msg = packet(frame, "Password 12531")
    answer = camera.inspect(msg)
    assert answer["protected"] and not answer["found"] and camera.watcher.last is None
    camera.watcher.index.limit = 2
    assert locate(camera, frame, label) is None


def test_projection_recovers_number_only_proposals_but_not_conflicts(monkeypatch):
    image = pixels("case-06-start.png")
    reader = VisibleRow(ROOT / "models")
    q = "Резерв 54527"
    assert reader.locate(image, [], q, lambda: False)
    previous = reader.reader._read

    def conflict(gray, boxes, cancel, *, height=22):
        if len(boxes) == 2:
            return [(q.lower(), 0.999), ("54528", 0.99)]
        return previous(gray, boxes, cancel, height=height)

    monkeypatch.setattr(reader.reader, "_read", conflict)
    assert reader.locate(image, [], q, lambda: False) is None


def test_overflow_or_fragment_rejects():
    image = pixels("case-28-before.png")
    reader = VisibleRow(ROOT / "models")
    many = [
        (0.05, k / 100, 0.30, (k + 0.78) / 100, "заявка 17781", 0.999)
        for k in range(MAX_PROPOSALS + 1)
    ]
    assert reader.locate(image, many, "Заявка 17781", lambda: False) is None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    box = (5 / w, 222 / h, 130 / w, 243 / h)
    assert fields(gray, box)
    gray[227:241, 132:134] = 0
    assert not fields(gray, box)
