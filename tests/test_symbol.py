"""The icon head can advise, but never arm an input or hide uncertainty."""

import base64
from pathlib import Path

import cv2
import numpy as np
import pytest

from shira.camera import Camera, Cancelled
from shira.symbol import load_model, requested

MODELS = Path(__file__).resolve().parents[1] / "models"


@pytest.mark.parametrize(
    "query,name",
    [
        ("Широ, покажи значок поиска!", "search"),
        ("Найди иконку настроек", "settings"),
        ("где здесь значок дискетки?", None),
        ("Значок «Выравнивание по центру»", None),
        ("Где значок по правому краю?", "align right"),
        ("Show me the search icon", "search"),
        ("icon show desktop", None),
        ("покажи значок", None),
        ("Папка", None),
        ("иконка настроек слева", None),
        ("Закрой значок справа", None),
        ("значок поиска 2", None),
        ("поиск", None),
        ("не показывай значок удаления", None),
        ("значок +поиска", None),
        ("иконка поиска/папки", None),
        ("значок поиска или настроек", None),
        (None, None),
        ("значок \x00поиска", None),
        (" " * 181 + "search icon", None),
    ],
)
def test_request_scope(query, name):
    assert requested(query) == name


def panel():
    y = 65
    x = np.full((310, 550, 3), 247, np.uint8)
    for cx, axes in ((70, [(27, 0), (0, 27)]), (165, [(27, 27), (27, -27)])):
        for dx, dy in axes:
            cv2.line(
                x,
                (cx - dx // 2, y - dy // 2),
                (cx + dx // 2, y + dy // 2),
                (63, 31, 26),
                2,
                cv2.LINE_AA,
            )
    ink = (30, 30, 30)
    cv2.circle(x, (257, 62), 10, ink, 2, cv2.LINE_AA)
    cv2.line(x, (265, 70), (274, 79), ink, 2, cv2.LINE_AA)
    for cx in [348, 355, 362]:
        cv2.circle(x, (cx, y), 2, ink, -1, cv2.LINE_AA)
    cv2.rectangle(x, (438, 58), (462, 73), ink, 2, cv2.LINE_AA)
    cv2.rectangle(x, (439, 54), (446, 58), ink, -1, cv2.LINE_AA)
    return x


def packet(x, target, stream=3):
    return {
        "op": "watch",
        "hint": True,
        "stream": stream,
        "target": target,
        "width": x.shape[1],
        "height": x.shape[0],
        "rgb": base64.b64encode(x[:, :, ::-1].tobytes()).decode(),
    }


def test_pixel_request_cache_changes_and_cancellation(monkeypatch):
    client = Camera(None, MODELS)
    x = panel()
    q = "Покажи значок поиска"
    first = client.inspect(packet(x, q))
    assert first["hint"] and first["found"] and first["source"] == "glyph"
    assert not first["safe"] and not first["unique"]
    assert first["bbox"][0] < 260 / 550 < first["bbox"][2]
    assert first["bbox"][1] < 65 / 310 < first["bbox"][3]
    watcher = client.watcher
    point = watcher.pointer.symbols
    old = point.cached
    assert old is not None and watcher.pointer._cache is None

    assert client.inspect(packet(x, q)) == first
    # When called directly the point model can answer without a second
    # encoding. Watch itself also discards features on every task change.
    assert point.suggest(x, "new") is not None
    assert point.cached is old

    # Never override a refusal with an OCR label.
    def unexpected(*args, **kw):
        raise AssertionError("Unexpected fallback")

    advisor = (
        watcher.localized or watcher.choices or watcher.controls or watcher.pointer
    )
    monkeypatch.setattr(advisor, "suggest", unexpected)
    other = client.inspect(packet(x, "значок плюса"))
    assert other["found"] and other["bbox"][0] < 70 / 550 < other["bbox"][2]
    assert point.cached is not old
    old = point.cached
    x[100:200, :] = x[:100, :]
    twin = client.inspect(packet(x, "значок плюса"))
    assert twin["hint"] and not twin["found"] and not twin["safe"]
    assert point.cached is not old
    with pytest.raises(Cancelled):
        point.suggest(x, "search", lambda: True)
    assert point.cached is None
    assert point.suggest(np.zeros_like(x), "search") is None
    assert point.cached is not None
    watcher.reset()
    assert point.cached is None
    assert point.suggest(x, "other") is None
    assert point.cached is None
    with pytest.raises(ValueError):
        point.suggest(x.astype(np.float16), "search")
    assert point.cached is None


def test_verify_model(tmp_path):
    params = load_model(MODELS / "window_symbol.npz")
    assert sum(x.size for x in params.values()) == 998
    assert all(not x.flags.writeable for x in params.values())
    p = tmp_path / "bad.npz"
    for update in (
        {"extra": 1},
        {"v": np.zeros((1, 24), np.float32)},
        {"bias": np.float32(np.nan)},
        {"bias": np.float32(128)},
        {"w": np.zeros((25000,))},
    ):
        np.savez(p, **{**params, **update})
        with pytest.raises(ValueError):
            load_model(p)
