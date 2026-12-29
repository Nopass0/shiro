"""Сборка учебной книги и проверка геометрии автономно от Windows."""

import io
import os
import zipfile
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from bench.office_calc_window import PROFILE, Window, find_probe, isolated, layout
from bench.office_web.artifacts import workbook
from bench.office_web.verify import sheet_values


def test_original_sheet_and_temporary_settings():
    original = workbook("zone", [("Центр", 12, 40, 31600)])
    raw = layout(original, 125)
    assert original != raw
    assert sheet_values(original) == sheet_values(raw)
    with zipfile.ZipFile(io.BytesIO(raw)) as outer:
        body = ET.fromstring(outer.read("xl/worksheets/sheet1.xml"))
        view = body.find("./{*}sheetViews/{*}sheetView")
        assert view.get("zoomScale") == "125"
        assert view.find("./{*}pane") is None
    with pytest.raises(ValueError):
        layout(original, 42)
    bindings = ET.fromstring(PROFILE).findall("./item/node/prop/value")
    assert [v.text for v in bindings] == [".uno:Save"]


@pytest.mark.skipif(os.name == "nt", reason="На Win32 нужен выделенный процесс.")
def test_windows_only():
    with pytest.raises(RuntimeError), isolated():
        pass


def test_rejects_window_chrome_and_text():
    app = Window(None, None)
    for p in ((0, 121), (13, 99), (True, 400), (-1, 0)):
        with pytest.raises(ValueError):
            app.click(*p)
    for value in (True, "19", "меню", -2, 1_000_000_000):
        with pytest.raises(ValueError):
            app.type(value)


@pytest.mark.parametrize("x,y,w,h", [(34, 149, 140, 18), (51, 188, 174, 23)])
def test_probe_requires_empty_cell_below_the_source(x, y, w, h):
    screen = np.full((730, 1030, 3), 255, np.uint8)
    screen[y:690, x + w : x + 4 * w + 1 : w] = 210
    screen[y:690:h, x:] = 210
    for i in (0, 1, 2):
        for j in range(4):
            if i != 2 or j != 1:
                xx, yy = x + (j + 1) * w - 40, y + i * h + 4
                screen[yy : yy + 8, xx : xx + 34] = 25
    assert find_probe(screen) == (x + w + w // 2, y + 2 * h + h // 2)
    screen[y + 2 * h + 4 : y + 2 * h + 10, x + w + 6 : x + w + 11] = 28
    with pytest.raises(ValueError):
        find_probe(screen)
    with pytest.raises(ValueError):
        find_probe(np.zeros_like(screen))


def test_stalled_worker_does_not_block_read():
    import subprocess
    import sys

    from bench.office_calc_window import Deadline

    with (
        subprocess.Popen(
            [sys.executable, "-I", "-B", "-S", "-c", "import time; time.sleep(10)"],
            stdout=subprocess.PIPE,
            bufsize=0,
        ) as process,
        Deadline(process, grace=0.2),
    ):
        with pytest.raises(RuntimeError, match="канал"):
            Window(None, process).read(1)
        assert process.wait(timeout=1) != 0


def test_unbuffered_binary_frame_crosses_many_writes():
    import subprocess
    import sys

    from bench.office_calc_window import Deadline

    size = 2048 * 1080 * 4
    program = """
import os, sys
if os.name == 'nt':
    import msvcrt
    msvcrt.setmode(sys.stdout.fileno(), os.O_BINARY)
sys.stdout.buffer.write(b"FRAME 2048 1080 1\\n")
for _ in range(2048 * 1080 * 4 // 1024):
    sys.stdout.buffer.write(bytes(range(256)) * 4)
sys.stdout.buffer.write(b"OK\\n")
"""
    with (
        subprocess.Popen(
            [sys.executable, "-I", "-B", "-S", "-c", program],
            stdout=subprocess.PIPE,
            bufsize=0,
        ) as process,
        Deadline(process, grace=10),
    ):
        transport = Window(None, process)
        assert transport.line() == "FRAME 2048 1080 1"
        assert transport.read(size) == bytes(range(256)) * (size // 256)
        assert transport.line() == "OK"
        assert process.wait(timeout=2) == 0


def test_visible_blue_frame_is_required_both_before_and_after_enter():
    from shira.calc_read import Grid
    from shira.calc_view import View

    x, y = 35, 154
    frame = np.full((697, 1024, 3), 255, np.uint8)
    grid = Grid(
        tuple(range(x, x + 4 * 170 + 1, 170)), tuple(range(y, y + 12 * 23 + 1, 23))
    )
    view = View(grid)
    rect = (170, 46, 339, 68)
    l, t, r, b = view.screen(rect)
    assert (l, t, r, b) == grid.rect(2, 1)
    assert not view.selected(frame, rect)
    frame[t - 1 : b + 1, l - 1] = [212, 120, 0]
    frame[t - 1, l:r] = [212, 120, 0]
    assert not view.selected(frame, rect)
    frame[b, l:r] = [212, 120, 0]
    assert view.selected(frame, rect)
    assert not view.selected(frame, rect, advance=True)
    frame[b + 23, l:r] = [212, 120, 0]
    assert view.selected(frame, rect, advance=True)
    frame[b + 15, l:r] = [212, 120, 0]
    assert not view.selected(frame, rect, advance=True)


def test_window_training_and_lab_cases_are_separate():
    import hashlib
    import json
    from pathlib import Path

    from bench.office_calc_native import cases

    training = json.loads(Path("reports/office-calc-window-training.json").read_bytes())
    assert (
        training["sha256"]
        == hashlib.sha256(Path("models/calc_win.npz").read_bytes()).hexdigest()
    )
    assert training["initial_dev"]["incorrect_numbers"] > 0
    assert training["reader_dev"] == {"rejected": 0, "incorrect": 0}
    assert training["baseline_dev"]["incorrect_numbers"] > 0
    native = cases("native")
    holdout = cases("holdout")
    seeds = {seed for seed, _ in native + holdout}
    assert len(seeds) == len(native) + len(holdout)
    assert seeds.isdisjoint(
        {training["training"]["seed"], training["development"]["seed"]}
    )


def test_unchanged_xlsx_and_tamper_detection(tmp_path):
    from bench.office_calc import imported

    app = Window(tmp_path, None)
    app.path = tmp_path / "new.xlsx"
    app.source = layout(workbook("zone", [("Юг", 7, 8, 9)]), 125)
    app.path.write_bytes(app.source)
    assert imported(app.save())["D3"] == 9
    app.path.write_bytes(app.source + b"tampered")
    with pytest.raises(ValueError):
        app.save()


def test_selection_only_normalizes_single_light_pixel_at_right_border():
    from shira.calc_read import Grid
    from shira.calc_view import View

    view = View(
        Grid(
            (35, 205, 375, 545, 715), (154, 177, 200, 223, 244, 265, 286, 307, 328, 349)
        )
    )
    blank = np.full((697, 1024, 3), 255, np.uint8)
    old = blank.copy()
    old[211, 374] = [255, 255, 247]
    clicked = blank.copy()
    clicked[211, 374] = [212, 120, 0]
    assert np.array_equal(
        view.page(old, stabilize=True), view.page(clicked, stabilize=True)
    )
    old[211, 374] = [40, 20, 10]
    assert not np.array_equal(
        view.page(old, stabilize=True), view.page(clicked, stabilize=True)
    )
    old[211, 374] = 255
    old[211, 373] = [255, 255, 247]
    assert not np.array_equal(
        view.page(old, stabilize=True), view.page(clicked, stabilize=True)
    )


def test_win32_frame_spread_is_total_bgr_standard_deviation():
    from bench.office_calc_window import spread

    assert spread(np.zeros((600, 900, 3), np.uint8)) == 0
    for image in (
        np.asarray([[[0, 255, 0]]], np.uint8),
        np.arange(22200, dtype=np.uint8).reshape(74, 100, 3),
    ):
        assert np.isclose(spread(image), image.std(), atol=1e-8, rtol=0)


def test_autofill_handle_over_spellcheck_underlining():
    from shira.calc_read import Grid
    from shira.calc_view import View

    view = View(
        Grid(
            (35, 205, 375, 545, 715), (154, 177, 200, 223, 246, 269, 292, 315, 338, 359)
        )
    )
    blank = np.full((697, 1024, 3), 255, np.uint8)
    old = blank.copy()
    old[335, 378] = [175, 175, 255]
    clicked = blank.copy()
    clicked[335, 378] = [212, 120, 0]
    assert np.array_equal(
        view.page(old, stabilize=True), view.page(clicked, stabilize=True)
    )
    for y, x, bgr in [
        (335, 378, [175, 150, 255]),
        (335, 383, [175, 175, 255]),
        (330, 378, [175, 175, 255]),
    ]:
        temp = old.copy()
        temp[y, x] = bgr
        assert not np.array_equal(
            view.page(temp, stabilize=True), view.page(clicked, stabilize=True)
        )


def recovery_fixture():
    from types import SimpleNamespace

    from shira.calc_plan import Edit, Plan
    from shira.calc_view import NativeAgent, View

    blue = [212, 120, 0]
    base = np.full((697, 1024, 3), 255, np.uint8)
    base[154:, 205:716:170] = 204
    base[177:339:23, 36:] = 204
    base[359:630:21, 36:] = 204
    base[154, 36:] = 126
    base[322:329, 640:670] = 0
    view = View.locate(base)
    local_rect = (510, 161, 679, 183)
    assert view.screen(local_rect) == (546, 316, 715, 338)
    actor = NativeAgent(SimpleNamespace(model=None), ("Сумма",))
    actor.core.plan = Plan((Edit("Сумма", None, 10, local_rect),), 6, ())
    actor.core.retried = True
    actor.core.previous = view.page(base, stabilize=True)
    actor.core.phase = "clicked"
    actor.view = view
    editor = base.copy()
    editor[108:120, 188:200] = (59, 61, 237)
    editor[108:120, 212:226] = (80, 171, 24)
    editor[339:358, 547] = 0
    after = base.copy()
    after[338, 545:716] = blue
    after[359, 545:716] = blue
    selected = base.copy()
    selected[315, 545:716] = blue
    selected[338, 545:716] = blue
    return actor, editor, after, selected


def test_accidental_editor_cancel_and_recheck_before_type():
    actor, editor, after, selected = recovery_fixture()
    assert actor.next(editor).kind == "cancel"
    command = actor.next(after)
    assert command.kind == "refocus" and actor.recoveries == 1
    assert actor.click_point(command) == (672, 327)
    assert actor.next(selected).kind == "type"


@pytest.mark.parametrize("error", ["caret", "icon", "changed", "no_focus", "again"])
def test_wrong_editor_or_stale_sheet_cannot_retry(error):
    from shira.calc_read import Unreadable

    actor, editor, after, _ = recovery_fixture()
    if error == "caret":
        editor[349, 547] = 255
    if error == "icon":
        editor[108:120, 188:200] = 255
    if error in ("caret", "icon"):
        with pytest.raises(Unreadable):
            actor.next(editor)
        return
    assert actor.next(editor).kind == "cancel"
    if error == "changed":
        after[322, 641] = 255
    elif error == "no_focus":
        after[359, 545:716] = 204
    if error == "again":
        assert actor.next(after).kind == "refocus"
        after = editor
    with pytest.raises(Unreadable):
        actor.next(after)
    assert actor.phase == "halted"


def test_first_windows_holdout_used_separate_recorded_books():
    import hashlib
    import json
    from pathlib import Path

    from bench.office_calc_native import cases

    data = json.loads(Path("reports/office-calc-window-holdout.json").read_bytes())
    assert data["suite"] == "holdout"
    assert [(r["seed"], r["mode"]) for r in data["cases"]] == cases("holdout")
    assert all(r["saved_correct"] and r["ok"] for r in data["cases"])
    assert data["summary"]["passed"] == data["summary"]["count"] == 24
    assert data["summary"]["injected"] == data["summary"]["corrections"] == 4
    assert (
        data["summary"]["nonempty_saved_cells"]
        == data["replay"]["independent_cells"]
        == 812
    )
    assert data["summary"]["actions"] == data["replay"]["commands"]
    assert sum(data["replay"]["commands"].values()) == data["replay"]["frames"] == 110
    for name, digest in data["model_sha256"].items():
        assert hashlib.sha256(Path("models", name).read_bytes()).hexdigest() == digest


def test_first_sheet_requires_headers_and_two_stable_paints():
    from bench.office_calc_window import painted

    old = np.full((697, 1024, 3), 239, np.uint8)
    old[-22] = 155
    _, _, ordinary, _ = recovery_fixture()
    assert painted(old) is None and painted(ordinary) is None
    for j in range(4):
        ordinary[160:166, 45 + j * 170 : 75 + j * 170] = 0
    changed = ordinary.copy()
    changed[306, 610] = 0
    assert painted(changed) is not None
    frames = iter((old, ordinary, old, ordinary, changed, changed))
    app = Window(None, None)
    app.opening = True
    app.capture = lambda _: (next(frames), 1)
    assert app.first_frame(interval=0) is changed
    assert not app.opening and app.opening_extra == 5
    app.opening = True
    app.capture = lambda _: (old, 1)
    with pytest.raises(TimeoutError):
        app.first_frame(timeout=0)
    assert app.opening
