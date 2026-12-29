"""No private captures, prompts, logs or desktop hooks in these tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.windesk import validate
from shira.camera import Cancelled
from shira.window_features import Frame, _novel_boxes, field_boxes
from shira.window_point import WIDTH, Scorer, WindowPoint
from shira.window_text import Cue

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def engine():
    return WindowPoint(ROOT / "models")


def labels(words):
    return Frame(
        (720, 400),
        [
            (0.05 + i * 0.31, 0.3, 0.23 + i * 0.31, 0.4, w, 0.98)
            for i, w in enumerate(words)
        ],
        [],
    )


def test_clean_runtime():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from shira.window_point import WindowPoint; WindowPoint(); assert not set(sys.modules).intersection({'torch','onnx','PIL','bench','requests'})",
        ],
        cwd=ROOT,
        check=True,
    )


def test_parse_aliases():
    assert Cue.parse("Широ, покажи кнопку «Настройки»").phrase == "settings"
    assert Cue.parse("Открой папку «Таблица 71»").variants[0][0].digit == "71"
    assert Cue.parse("Right arrow icon beside Home").icons["forward"] == 1.0
    assert Cue.parse("Покажи поле справа от «Входящие»").phrase == "inbox"
    assert Cue.parse("Нажми кнопку Далее").phrase == "next"
    assert Cue.parse("thumbs up icon").icons["like"] == 1.0
    assert not Cue.parse("   ").phrase
    with pytest.raises(ValueError):
        Cue.parse("x" * 1025)


def test_cover_names_and_duplicates(engine):
    f = labels(["Маршрут 18.txt", "Маршрут 12.txt", "Сводка 18.txt"])
    hint, z = engine.scorer.score(f, Cue.parse("Открой файл «Маршрут 12.txt»"))
    assert len(z) == 3 and hint.point[0] == 324
    assert hint.confidence >= engine.scorer.threshold
    absent, _ = engine.scorer.score(f, Cue.parse("Маршрут 17.txt"))
    assert absent.confidence == 0
    dup = labels(["Save", "Save", "Close"])
    ambiguous, _ = engine.scorer.score(dup, Cue.parse("Нажми Save"))
    assert ambiguous.confidence == 0
    button, _ = engine.scorer.score(dup, Cue.parse("Нажми Save справа"))
    assert button.point[0] == 324


def test_labels_in_two_languages(engine):
    f = labels(["File", "Save", "Close"])
    cue = Cue.parse("Покажи кнопку «Сохранить»")
    hint, _ = engine.scorer.score(f, cue)
    assert hint.point[0] == 324 and hint.source == "ocr"
    assert f.features(cue).shape == (3, WIDTH)
    assert np.isfinite(f.features(cue)).all()
    f = labels(["Закрыть", "Правка", "Сохранить"])
    hint, _ = engine.scorer.score(f, Cue.parse("Click Save"))
    assert hint.point[0] == 547
    empty = Frame((30, 30), [], [])
    assert engine.scorer.score(empty, cue)[0] is None


def test_empty_edit_boxes():
    bgr = np.full((122, 424, 3), 248, np.uint8)
    for y in (30, 85):
        cv2.rectangle(bgr, (116, y - 11), (310, y + 11), (40, 45, 55), 1)
    boxes = field_boxes(bgr)
    assert len(boxes) == 2
    assert [round((t + b) * 61) for _, t, _, b in boxes] == [30, 85]
    assert field_boxes(bgr[:6, :]) == []


def test_stacked_icons_preserve_small_captions():
    gray = np.full((160, 380), 253, np.uint8)
    for i in range(7):
        y = 16 + i * 18
        cv2.rectangle(gray, (2, y - 10), (16, y + 5), 117)
        cv2.putText(
            gray,
            f"Example {i + 10}.txt",
            (21, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            5,
            1,
            cv2.LINE_AA,
        )
    candidates = _novel_boxes(gray, [])
    for i in range(7):
        assert any(
            x < 45 and r > 67 and y < 12 + i * 18 < b for x, y, r, b in candidates
        )


def test_frame_changes_and_cleanup(engine):
    bgr = np.full((180, 360, 3), 241, np.uint8)
    cv2.putText(
        bgr, "Save", (32, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (8, 12, 9), 2, cv2.LINE_AA
    )
    before = bgr.copy()
    engine.clear()
    best = engine.suggest(bgr, "Найди Save", threshold=0.0)
    assert best and best.point[0] < 150
    same = engine.suggest(bgr.copy(), "Найди Save", threshold=0.0)
    assert same == best
    shifted = np.roll(bgr, 135, axis=1)
    later = engine.suggest(shifted, "Найди Save", threshold=0.0)
    assert later and later.point[0] > 155
    assert np.array_equal(before, bgr)
    engine.clear()
    assert (
        engine._cache is None and engine.reader.last is None and not engine.reader.cache
    )
    assert engine.suggest(np.zeros_like(bgr), "Save") is None
    assert engine.suggest(bgr, "") is None
    with pytest.raises(ValueError):
        engine.suggest(bgr.astype(float), "Save")
    with pytest.raises(ValueError):
        engine.suggest(bgr, "Save", threshold=1.5)
    with pytest.raises(Cancelled):
        engine.suggest(bgr, "Save", cancel=lambda: True)


def test_no_cache_and_bad_weights(tmp_path):
    offline = WindowPoint(ROOT / "models", ttl=0)
    image = np.full((100, 310, 3), 225, np.uint8)
    assert offline.suggest(image, "Settings") is None
    assert (
        offline._cache is None
        and not offline.reader.cache
        and offline.reader.last is None
    )
    bad = tmp_path / "bad.npz"
    np.savez(bad, version=-1)
    with pytest.raises(ValueError):
        Scorer(bad)


def test_requested_domains_only():
    def item(domain):
        return {
            "image_path": f"{domain}/original/client_original_20260101_000000.png",
            "gt_bbox": [0.2, 0.1, 0.5, 0.4],
            "content": "Button",
        }

    a, b = item("Utilities"), item("Browsers")
    b["gt_bbox"] = [-1, -2, 0, 0]
    data = json.dumps([a, b]).encode()
    assert list(validate(data, {"Utilities"})) == [a["image_path"]]
    with pytest.raises(ValueError):
        validate(data, {"Browsers"})
