"""The live feed may suggest an element, but guesses cannot ask for input."""

import base64
import runpy
from pathlib import Path

import numpy as np
import pytest

from shira.camera import Camera, Cancelled

ROOT = Path(__file__).resolve().parents[1]
chart = runpy.run_path(str(ROOT / "tests/watch/charts.py"))["chart"]


def packet(index=16, **changes):
    return {
        "op": "watch",
        "hint": True,
        "stream": 3,
        "target": "Найди кнопку Каталог",
        "width": 560,
        "height": 368,
        "rgb": base64.b64encode(chart(index)).decode("ascii"),
        **changes,
    }


def test_live_semantic_and_exact_streams_do_not_share_evidence():
    client = Camera(None, ROOT / "models")
    first = client.inspect(packet())
    assert first["hint"] and first["found"] and first["source"] == "ocr"
    assert not first["safe"] and not first["unique"]
    assert first["bbox"][0] < 146 / 560 < first["bbox"][2]
    second = client.inspect(packet(17))
    assert second["bbox"][0] < 414 / 560 < second["bbox"][2]
    assert second["bbox"][0] > first["bbox"][2]
    pointer = client.watcher.pointer
    assert pointer._cache is not None
    assert client.inspect(packet(17)) == second
    client.watcher.reset()
    assert pointer._cache is None and not pointer.reader.cache
    assert client.watcher.last is None and client.watcher.stream is None
    none = client.inspect(packet(5))
    assert not none["safe"] and not none["found"] and none["hint"]
    # Exact-label mode uses an independent reader and cannot reuse the hint.
    client.watcher.accurate = lambda *args: []
    result = client.inspect(packet(5, hint=False))
    assert not result["found"] and "hint" not in result
    assert pointer._cache is None


def test_request_and_cancellation_are_checked_before_pointing():
    camera = Camera(None, ROOT / "models")
    with pytest.raises(ValueError, match="watch target"):
        camera.inspect(packet(hint="yes"))
    with pytest.raises(Cancelled):
        camera.inspect(packet(), lambda: True)
    result = camera.inspect(packet(target="пароль"))
    assert result["protected"] and not result["safe"]
    assert camera.watcher.pointer is None
    with pytest.raises(ValueError, match="watch target"):
        camera.watcher.locate(
            np.zeros((300, 400, 3), np.uint8), False, "Каталог", hint=True
        )
