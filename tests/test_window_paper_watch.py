"""Check that the preview mode never supplies click evidence to the worker."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import pytest

from shira.camera import Camera, Cancelled

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def image():
    return cv2.imdecode(
        np.fromfile(ROOT / "data/window-paper/dev0.png", dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )


def packet(image, query, *, hint=True, stream=101):
    return {
        "op": "watch",
        "hint": hint,
        "stream": stream,
        "target": query,
        "width": image.shape[1],
        "height": image.shape[0],
        "rgb": base64.b64encode(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).decode("ascii"),
    }


@pytest.mark.parametrize(
    "role,label,src",
    [
        ("сумма", "1 482,00", "amount"),
        ("надпись", "Дело 837-Б", "text"),
        ("поле", "Редактор", "edit"),
        ("список", "Версия", "select"),
        ("флажок", "Показать смету", "check-on"),
        ("флажок", "Оставить пометки", "check-off"),
        ("переключатель", "Буклет", "radio-off"),
        ("переключатель", "Плакат", "radio-on"),
        ("кнопка", "К эскизу", "button"),
    ],
)
def test_paper_preview_only(image, role, label, src):
    client = Camera(None, ROOT / "models")
    msg = packet(image, f"На форме {role} «{label}»")
    result = client.inspect(msg)
    assert result["found"] and result["hint"] and result["source"] == "paper-" + src
    assert not result["safe"] and not result["protected"] and not result["unique"]
    assert result["label"] == label and client.watcher.pointer is None
    assert (
        0 < result["confidence"] <= 1
        and "action" not in result
        and "target" not in result
    )
    l, t, r, b = result["bbox"]
    assert (r - l) * image.shape[1] >= 6 and (b - t) * image.shape[0] >= 5
    assert client.inspect(msg) == result


def test_unsupported_input_never_uses_fuzzy_advisor(image):
    client = Camera(None, ROOT / "models")
    for invalid in [
        "сумма «482,00»",
        "сумма «1 482,01»",
        "поле «Редактора»",
        "список «Редактор»",
        "поле «Форма.txt»",
        "ввод текста",
        "список «Версия» и «Сумма»",
        "кнопка « »",
    ]:
        result = client.inspect(packet(image, "На форме " + invalid))
        assert not result["found"] and not result["safe"]
        assert client.watcher.pointer is None


def test_frame_cancellation_and_privacy(image, monkeypatch):
    client = Camera(None, ROOT / "models")
    q = "На форме сумма «1 482,00»"
    msg = packet(image, q)
    assert client.inspect(msg)["found"]
    blank = np.full_like(image, 220)
    assert not client.inspect(packet(blank, q))["found"]
    assert client.inspect(packet(image, q))["found"]
    result = client.inspect(packet(image, "На форме поле «Пароль»"))
    assert result["protected"] and not result["found"] and client.watcher.last is None
    with pytest.raises(Cancelled):
        client.inspect(msg, lambda: True)
    assert client.watcher.last is None

    def blocked(*args, **kwargs):
        pytest.fail("Paper recognition outside a form hint")

    monkeypatch.setattr(client.watcher.paper, "locate", blocked)
    client.watcher.accurate = lambda *args: []
    result = client.inspect(packet(image, q, hint=False))
    assert "hint" not in result and not result["safe"]
    client.watcher.reset()
    assert client.watcher.stream is None and not client.watcher.index.cache
