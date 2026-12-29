"""Regression tests on explicitly fictional training panels. No GUI needed."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from bench.window_select import check_results, require_freeze
from bench.window_system import tree_hint
from shira.camera import Camera, Cancelled
from shira.window_control import WindowControl
from shira.window_point import WindowPoint
from shira.window_select import SelectScorer, WindowSelect, role
from shira.window_text import Cue

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def panel(i=0):
    data = ROOT / "data/window-select/nt" / f"train{i:03d}.png"
    return cv2.imdecode(np.fromfile(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def watch_packet(frame, query, hint=True):
    return {
        "op": "watch",
        "hint": hint,
        "target": query,
        "stream": 20,
        "width": frame.shape[1],
        "height": frame.shape[0],
        "rgb": base64.b64encode(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).decode("ascii"),
    }


def test_no_training_import_at_inference():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from shira.window_select import WindowSelect; import sys; WindowSelect(); "
                "assert not {'torch','onnx','requests','bench'}.intersection(sys.modules)"
            ),
        ],
        cwd=ROOT,
        check=True,
    )


def test_role_names_in_quotes_and_ambiguous_requests():
    for text in (
        'Find "checkbox.txt"',
        "Покажи поле «Переключатель»",
        'Press "radio button"',
        'Select "x" checkbox dropdown',
        "Choose an input",
    ):
        assert role(Cue.parse(text), text) is None


def test_actual_checkbox_radio_and_list_capture_with_negative_queries():
    engine = WindowSelect(MODELS)
    image = panel()
    for text, expected, role_name in (
        ("Нажми на стрелку списка Язык", (474, 50), "select"),
        ("Покажи флажок «Visible»", (31, 252), "check"),
        ("Choose Flat radio button", (327, 251), "radio"),
    ):
        hint = engine.suggest(image, text)
        assert hint.source == "control-" + role_name
        assert max(abs(p - q) for p, q in zip(hint.point, expected)) < 3
    for text in (
        'Click the "Layout" dropdown',
        'Click the "Flat" checkbox',
        'Click the "Absent" radio button',
    ):
        assert engine.suggest(image, text) is None
    duplicate = np.vstack([image, image])
    assert engine.suggest(duplicate, "Click Visible checkbox") is None
    assert (
        engine.suggest(np.full_like(image, 255), "Show the Language dropdown") is None
    )


def test_cancel_timeout_and_malformed_model(tmp_path):
    engine = WindowSelect(MODELS)
    im = panel()
    query = "Show the Language dropdown"
    assert engine.suggest(im, query)
    assert engine._cache
    with pytest.raises(Cancelled):
        engine.suggest(im, query, cancel=lambda: True)
    assert (
        engine._cache is None
        and engine.control._cache is None
        and not engine.base.reader.cache
    )
    base = WindowPoint(MODELS, ttl=0)
    engine = WindowSelect(MODELS, control=WindowControl(MODELS, base=base))
    assert engine.suggest(im, query)
    assert engine._cache is None and not base.reader.cache
    with pytest.raises(ValueError):
        engine.suggest(im, query, threshold=-0.1)
    with pytest.raises(ValueError):
        engine.suggest(im.astype(np.float32), query)
    with np.load(MODELS / "window_select.npz", allow_pickle=False) as data:
        weights = dict(data)
    weights["offset"][1] = np.inf
    damaged = tmp_path / "a.npz"
    np.savez(damaged, **weights)
    with pytest.raises(ValueError):
        SelectScorer(damaged)


def test_read_only_selection_packet_never_arms_file_mode(monkeypatch):
    c = Camera(None, MODELS)
    frame = panel()
    for q, expected in (
        ("Нажми на стрелку списка Язык", "select"),
        ("Покажи флажок «Visible»", "check"),
        ("Choose Flat radio button", "radio"),
    ):
        result = c.inspect(watch_packet(frame, q))
        assert (
            result["hint"]
            and result["found"]
            and result["source"] == "control-" + expected
        )
        assert not result["safe"] and not result["unique"]
        l, t, r, b = result["bbox"]
        assert (r - l) * frame.shape[1] >= 6 and (b - t) * frame.shape[0] >= 5
    assert c.watcher.choices._cache is not None
    c.watcher.reset()
    assert c.watcher.choices._cache is None

    def reject(*args, **kwargs):
        pytest.fail("unexpected choice prediction")

    monkeypatch.setattr(c.watcher.choices, "suggest", reject)
    assert not c.inspect(watch_packet(frame, 'Find "checkbox.txt"'))["safe"]
    c.watcher.accurate = lambda *_: []
    assert not c.inspect(watch_packet(frame, "Visible", hint=False))["safe"]


def test_report_freeze_and_per_kind_guard():
    report = json.loads((ROOT / "reports/window-select-nt.json").read_text())
    assert require_freeze() == report["freeze"]
    check_results(report)
    report["select"]["by_role"]["check"]["offered_passed"] = 0
    with pytest.raises(SystemExit, match="check"):
        check_results(report)


def test_msaa_preview_rejects_duplicates_hidden_names_and_suffix_changes():
    row = "Quarter 3.txt", True, (10, 20, 110, 40)
    assert tree_hint("Quarter 3.txt", [row], True) == (60, 30)
    assert tree_hint("Quarter 3", [row], True) is None
    assert tree_hint("Quarter 3.txt", [row, row], True) is None
    assert tree_hint("Quarter 3.txt", [row], False) is None
    assert tree_hint("Quarter 3.txt", [(row[0], False, row[2])], True) is None
