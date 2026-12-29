"""No desktop or network dependency. Color is BGR outside the worker packet."""

from __future__ import annotations

import base64
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from shira.camera import Camera, Cancelled
from shira.window_control import ControlScorer, WindowControl, route
from shira.window_point import WindowPoint
from shira.window_text import Cue

MODELS = Path(__file__).resolve().parents[1] / "models"


def form(left=130):
    im = np.full((260, 490, 3), 240, np.uint8)
    for j, label in enumerate(["City", "Region", "Office"]):
        y = 58 + j * 45
        cv2.putText(
            im,
            label,
            (28, y + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0,) * 3,
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(im, (left, y), (460, y + 23), (65,) * 3, -1)
        cv2.rectangle(im, (left + 2, y + 2), (458, y + 21), (255,) * 3, -1)
    poly = np.array(
        [[25, 10], [15, 19], [25, 28], [25, 23], [33, 23], [33, 15], [25, 15]]
    )
    cv2.fillPoly(im, [poly], (0, 192, 95))
    return im


def packet(target, frame=None, *, stream=7, hint=True):
    im = form() if frame is None else frame
    return {
        "op": "watch",
        "target": target,
        "hint": hint,
        "stream": stream,
        "width": im.shape[1],
        "height": im.shape[0],
        "rgb": base64.b64encode(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).decode("ascii"),
    }


def test_control_advisor_has_no_training_or_benchmark_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from shira.window_control import WindowControl; import sys; WindowControl(); "
            "assert not {'torch','bench','onnx','PIL','requests'}.intersection(sys.modules)",
        ],
        cwd=MODELS.parent,
        check=True,
    )


def test_control_routes_do_not_hijack_named_files_or_rows():
    for text in [
        "Найди «Прогноз 17.txt»",
        "Выбери строку «Станция»",
        'Click the "Back" button',
        'Click the "Save" button',
    ]:
        assert route(Cue.parse(text)) is None
    assert route(Cue.parse("Нажми на стрелку вперёд")) == "forward"
    assert route(Cue.parse('Click the "Region" field')) == "field"


def test_camera_hint_follows_the_input_and_revokes_its_cache():
    camera = Camera(None, MODELS)
    query = 'Click the "City" field'
    first = camera.inspect(packet(query))
    assert first["hint"] and first["source"] == "control-field"
    assert not first["safe"] and not first["unique"]
    assert (
        first["bbox"][0] > 120 / 490 and first["bbox"][1] < 68 / 260 < first["bbox"][3]
    )
    moved = camera.inspect(packet(query, form(185)))
    assert moved["bbox"][0] > 180 / 490 and not moved["safe"]
    watch = camera.watcher
    controls = watch.controls
    assert controls._cache is not None and controls.base is watch.pointer
    arrow = camera.inspect(packet("Нажми на стрелку назад", stream=8))
    assert arrow["hint"] and arrow["source"] == "control-arrow"
    assert not arrow["unique"] and not arrow["safe"]
    assert arrow["bbox"][0] < 24 / 490 < arrow["bbox"][2]
    assert controls._cache is None and not watch.pointer.reader.cache
    assert not camera.inspect(packet('Click the "Wrong" field'))["found"]
    assert camera.inspect(packet("пароль"))["protected"]
    assert controls._cache is None and watch.last is None


def test_exact_mode_never_consults_control_advisor(monkeypatch):
    camera = Camera(None, MODELS)
    camera.inspect(packet('Click the "City" field'))

    def forbidden(*a, **kw):
        pytest.fail("Semantic advisor invoked in exact-label mode")

    monkeypatch.setattr(camera.watcher.controls, "suggest", forbidden)
    # Even the hint path must preserve OCR when an extension follows
    # what would otherwise look like a field command.
    for name in ("Найди «Поле 17.txt»", 'Find "input.csv"'):
        result = camera.inspect(packet(name))
        assert not result["safe"]
    camera.watcher.accurate = lambda *_: []
    verdict = camera.inspect(packet("Прогноз 17.txt", hint=False))
    assert not verdict["safe"] and "hint" not in verdict
    assert camera.watcher.controls._cache is None


def test_compatible_output_and_cancel_no_retained_cache():
    base = WindowPoint(MODELS, ttl=0)
    ctrl = WindowControl(MODELS, base=base)
    screen = form()
    text = 'Click "Region"'
    assert ctrl.suggest(screen, text) == base.suggest(screen, text)
    assert ctrl.suggest(screen, 'Click the "City" field') is not None
    assert ctrl._cache is None and base._cache is None and not base.reader.cache
    with pytest.raises(Cancelled):
        ctrl.suggest(screen, 'Click the "City" field', cancel=lambda: True)
    with pytest.raises(ValueError):
        ctrl.suggest(screen, "City", threshold=1.1)
    with pytest.raises(ValueError):
        ctrl.suggest(screen.astype(float), "City")
    assert ctrl.suggest(np.zeros_like(screen), "Нажми на стрелку назад") is None


def test_malformed_weights_fail_closed(tmp_path):
    f = tmp_path / "broken.npz"
    with np.load(MODELS / "window_control.npz", allow_pickle=False) as data:
        arrays = dict(data)
        arrays["fh"][0] = np.nan
    np.savez(f, **arrays)
    with pytest.raises(ValueError):
        ControlScorer(f)


def test_fixture_invalid_bounds_keep_diagnostics_without_clamping(tmp_path):
    import json
    from bench.window_dialog import pages

    im = form()
    cv2.imencode(".bmp", im)[1].tofile(tmp_path / "frame000.bmp")
    (tmp_path / "controls.tsv").write_text(
        "0\t0\tedit\tCity\t50\t20\t510\t41\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"Bad control bounds on page 0 .*edit\[0\]"):
        next(pages(tmp_path, tmp_path))
    meta = json.loads((tmp_path / "invalid.json").read_text(encoding="utf-8"))
    assert meta["width"] == 490 and meta["invalid_indices"] == [0]
    assert meta["controls"][0]["box"] == [50, 20, 510, 41]
    assert np.array_equal(
        cv2.imdecode(np.fromfile(tmp_path / "invalid.png", dtype=np.uint8), 1), im
    )


def test_controls_windows_vs_wine_and_clipped_border():
    # The independent calibration pages use fictional controls and names.
    import json
    from shira.window_control import edit_boxes

    control = WindowControl(MODELS)
    for renderer in ("nt", "wine"):
        p = MODELS.parent / "data" / "window-control" / renderer
        meta = json.loads((p / "training.json").read_text(encoding="utf-8"))
        assert set(meta["splits"]) == {"train", "dev"}
        for i in (0, 2):
            image = cv2.imdecode(np.fromfile(p / f"dev{i:03d}.png", dtype=np.uint8), 1)
            for gt in meta["splits"]["dev"][i]["controls"]:
                if gt["kind"] != "arrow":
                    continue
                hit = control.suggest(image, "Click the " + gt["label"] + " arrow")
                assert hit and hit.source == "control-arrow"
                l, t, r, b = gt["box"]
                assert l <= hit.point[0] < r and t <= hit.point[1] < b
    # No right or bottom dark edge. White on light grey is below the
    # contrast required by the general two-line candidate detector.
    screen = np.full((180, 280, 3), 240, np.uint8)
    screen[55:74, 51:237] = 255
    screen[55:57, 51:237] = 105
    screen[55:74, 51:53] = 105
    assert any(
        l < 130 / 280 < r and t < 60 / 180 < b for l, t, r, b in edit_boxes(screen)
    )
    assert edit_boxes(np.full_like(screen, 255)) == []


def test_role_specific_failure_is_visible_even_if_overall_accuracy_is_high():
    import copy
    import json
    from bench.window_dialog import check_results

    report = json.loads(
        (MODELS.parent / "reports/window-controls-test.json").read_text(
            encoding="utf-8"
        )
    )
    check_results(report)
    for role in ("input", "arrow", "button"):
        damaged = copy.deepcopy(report)
        damaged["control"]["results"][role]["offered_passed"] = 0
        with pytest.raises(SystemExit, match=role):
            check_results(damaged)
