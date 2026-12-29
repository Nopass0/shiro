"""Pixel-only checkbox scans on fictional Win32 training windows."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from shira.camera import Cancelled
from shira.panel import UNIT
from shira.window_address import WindowAddress, equivalent
from shira.window_box import BoxReader, patches
from shira.window_units import SYMBOLS, CaptionReader, decode

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def picture(which="nt", page=0):
    path = ROOT / "data/window-select" / which / f"train{page:03d}.png"
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


@pytest.fixture(scope="module")
def reader():
    return WindowAddress(MODELS)


def test_import_and_run_without_training_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, numpy as np; from shira.window_address import WindowAddress; "
                "assert WindowAddress().scan(np.zeros((110,300,3),np.uint8))==[]; "
                "assert not set(sys.modules).intersection({'torch','onnx','PIL','bench','requests'})"
            ),
        ],
        cwd=ROOT,
        check=True,
    )


@pytest.mark.parametrize("name,ext", [("box", "npz"), ("caption", "onnx")])
def test_models_are_the_best_recorded(name, ext):
    path = MODELS / f"window_{name}.{ext}"
    report = json.loads(
        (ROOT / f"reports/window-{name}-training.json").read_text(encoding="utf8")
    )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == report["sha256"]
    if name == "caption":
        values = report["validation"]
        assert max(values, key=lambda s: s["right"])["step"] == report["best_step"] > 0
        assert values[-1]["step"] == report["steps"]
        assert report["transfer_error"] < 0.001 and report["max_export_error"] < 0.001


@pytest.mark.parametrize("which", ["nt", "wine"])
def test_without_known_labels_and_in_order(reader, which):
    bgr = picture(which)
    immutable = bgr.copy()
    hits = reader.scan(bgr)
    assert [h.text for h in hits] == ["visible", "merge cells", "borders"]
    assert [h.checked for h in hits] == [True, False, False]
    for hit in hits:
        x, y = hit.point
        l, t, r, b = hit.box
        assert (
            25 <= x < 39 and l <= x / bgr.shape[1] <= r and t <= y / bgr.shape[0] <= b
        )
        assert 0.68 <= hit.confidence <= 1
    assert np.array_equal(bgr, immutable)
    a, b, c = reader.locate(bgr, ["Merge cells", "Absent", "Visible"])
    assert a == hits[1] and b is None and c == hits[0]


@pytest.mark.parametrize("which", ["nt", "wine"])
def test_russian_and_changed_frame(reader, which):
    bgr = picture(which, 1)
    hits = reader.scan(bgr)
    assert len(hits) == 3 and all(
        equivalent(h.text, label)
        for h, label in zip(hits, ["Объединить", "Видимый", "Границы"], strict=True)
    )
    assert [h.checked for h in hits] == [False, False, True]
    blank = 255 * np.ones_like(bgr)
    assert not reader.scan(blank)
    assert reader.locate(blank, ["Границы"]) == [None]
    reader.clear()


def test_duplicate_not_silently_selected(reader):
    bgr = picture()
    twins = np.hstack([bgr, bgr])
    assert len(reader.scan(twins)) == 6
    assert reader.locate(twins, ["Visible", "Merge cells", "Borders"]) == [None] * 3


def test_projection_for_original_pixels(reader):
    frame = picture()
    photo = np.zeros((820, 1450, 3), np.uint8)
    h, w = frame.shape[:2]
    corners = np.float32([[104, 70], [1216, 103], [1251, 743], [59, 757]])
    transform = cv2.getPerspectiveTransform(UNIT * np.float32([w - 1, h - 1]), corners)
    cv2.warpPerspective(frame, transform, photo.shape[1::-1], dst=photo)
    quad = corners / np.float32([1449, 819])
    hit = reader.locate(photo, ["Visible"], photo=True, quad=quad, aspect=w / h)[0]
    assert hit is not None and hit.checked
    expected = cv2.perspectiveTransform(np.float32([[[31, 252]]]), transform)[0, 0]
    assert np.linalg.norm(expected - hit.point) < 5


@pytest.mark.parametrize(
    "left,right",
    [
        ("Стоимость, $", "Стоимость, ₽"),
        ("Фаза 1", "Фаза 2"),
        ("1 234,00", "1 234.00"),
        ("Чек 8", "Чек B"),
        ("Сумма", "Сумма, ₽"),
        ("Стоимость %", "Стоимость"),
        ("Плата 10", "Плата"),
    ],
)
def test_value_is_literal(left, right):
    assert not equivalent(left, right)
    assert equivalent(left, left)


def test_no_guess_on_incomplete_or_invalid_input(reader, tmp_path):
    bgr = picture()
    for bad in ("Visible", [""], ["a"] * 65, ["«А»"], [None]):
        with pytest.raises(ValueError):
            reader.locate(bgr, bad)
    with pytest.raises(ValueError):
        reader.scan(bgr[:, :, 0])
    with pytest.raises(ValueError):
        reader.locate(bgr, ["Имя"], kind="unsupported")
    with pytest.raises(ValueError):
        reader.scan(bgr, quad=UNIT)
    with pytest.raises(ValueError):
        reader.scan(bgr, photo=True, quad=np.zeros((4, 2)))
    with pytest.raises(Cancelled):
        reader.scan(bgr, cancel=lambda: True)
    with pytest.raises(Cancelled):
        reader.locate(bgr, ["X"], cancel=lambda: True)
    with pytest.raises(ValueError):
        CaptionReader(MODELS / "window_read.onnx")
    with pytest.raises(ValueError):
        path = tmp_path / "other.npz"
        np.savez(path, version=2)
        BoxReader(path)


def test_state_decoder_and_empty_batch():
    g = np.zeros((16, 16), np.uint8)
    assert patches(g, []).shape == (0, 260)
    matrix = np.zeros((2, 8, len(SYMBOLS) + 1), dtype=np.float32)
    for i, ch in enumerate("₽₽ $$ €%"):
        if ch != " ":
            matrix[0, i, 1 + SYMBOLS.index(ch)] = 20
    assert decode(matrix)[0][0] == "₽$€%"
    assert decode(matrix)[1] == ("", 0)
