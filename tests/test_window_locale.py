"""Context checks use no saved screen, task coordinates or external process."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import pytest

from shira.camera import Camera, Cancelled
from shira.window_control import WindowControl
from shira.window_locale import WindowLocale, search_context
from shira.window_point import WindowPoint
from shira.window_select import WindowSelect

MODELS = Path(__file__).resolve().parents[1] / "models"


def sample(context=True):
    image = np.full((230, 570, 3), 240, np.uint8)
    for index, text in enumerate(["Find what", "Replace with"]):
        y = 25 + 45 * index
        cv2.putText(
            image,
            text,
            (20, y + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0,) * 3,
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(image, (145, y), (400, y + 24), (63,) * 3, -1)
        cv2.rectangle(image, (147, y + 2), (398, y + 22), (255,) * 3, -1)
        if context:
            cv2.putText(
                image,
                ["Find next", "Replace all"][index],
                (415, y + 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0,) * 3,
                1,
                cv2.LINE_AA,
            )
    return image


def test_translations_require_search_context_and_use_the_same_threshold():
    e = WindowLocale(MODELS)
    image = sample()
    source = e.choices.control._edits(image, lambda: False)
    assert search_context(source)
    for q, y in (
        ("Покажи поле поиска", 36),
        ("Покажи поле «Что»", 36),
        ("Покажи поле «Чем»", 82),
        ("Покажи поле замены", 82),
    ):
        hint = e.suggest(image, q)
        assert hint and hint.source == "control-field" and abs(hint.point[1] - y) < 5
        assert hint.confidence >= e.base.scorer.threshold
        assert e.suggest(sample(False), q) is None
    assert e.suggest(image, 'Click the "Find what" field')
    assert e.suggest(sample(False), 'Click the "Find what" field')
    with pytest.raises(Cancelled):
        e.suggest(image, "Покажи поле поиска", cancel=lambda: True)
    assert e.choices.control._cache is None
    with pytest.raises(ValueError):
        e.suggest(image, "Покажи поле поиска", threshold=1.1)


def test_no_retention_keeps_alias_resolution():
    base = WindowPoint(MODELS, ttl=0)
    choices = WindowSelect(MODELS, control=WindowControl(MODELS, base=base))
    locale = WindowLocale(MODELS, choices=choices)
    hint = locale.suggest(sample(), "Покажи поле «Чем»")
    assert hint and abs(hint.point[1] - 82) < 5
    assert choices._cache is None and choices.control._cache is None
    assert not base.reader.cache


def test_aliases_are_only_used_for_preview(monkeypatch):
    c = Camera(None, MODELS)
    frame = sample()
    packet = {
        "op": "watch",
        "hint": True,
        "target": "Покажи поле «Чем»",
        "stream": 5,
        "width": frame.shape[1],
        "height": frame.shape[0],
        "rgb": base64.b64encode(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).decode("ascii"),
    }
    result = c.inspect(packet)
    assert result["found"] and result["hint"] and result["source"] == "control-field"
    assert not result["safe"] and not result["unique"]
    assert result["bbox"][1] < 82 / frame.shape[0] < result["bbox"][3]

    def forbidden(*args, **kwargs):
        pytest.fail("language expansion outside preview")

    monkeypatch.setattr(c.watcher.localized, "suggest", forbidden)
    c.watcher.accurate = lambda *_: []
    exact = c.inspect({**packet, "hint": False})
    assert "hint" not in exact and not exact["safe"]
