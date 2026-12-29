"""One-shot, local-only camera search. No webcam, file selector or mouse required."""

from __future__ import annotations

import base64
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from bench.window_lens_cache import registry
from bench.window_lens_eval import Query, forms, grade, paired
from shira.camera import Camera, Cancelled
from shira.window_ink import surface
from shira.window_lens import LensHit, Observation, WindowLens, match, supported
from shira.window_ribbon import Ribbon, contrast, decode
from shira.window_stripe import INDEX, collapse, pattern, project, read, span
from shira.window_units import SYMBOLS, CaptionReader

MODELS = Path("models")


def test_sources_are_independent_without_network_or_raw_image_access():
    counts = Counter()
    for _, row in registry():
        counts["photos", row["split"]] += 1
        counts["requests", row["split"]] += len(row.get("text", []))
    assert counts["photos", "dev"] + counts["photos", "test"] == 267
    assert counts["requests", "dev"] == 102
    assert counts["requests", "test"] == 86
    windows = list(forms("dev"))
    assert len(windows) == 4
    for _, tasks in windows:
        assert len(tasks) == 15
        assert len({t.text for t in tasks}) == 15
        assert sum(t.box is None for t in tasks) == 5


def test_same_site_votes_and_number_separation():
    p = (0.2, 0.3, 0.4, 0.37, "Порт 894", 0.99)
    q = (0.21, 0.31, 0.401, 0.369, "ПОРТ 894", 0.97)
    rival = (0.2, 0.5, 0.4, 0.57, "Порт 894", 0.99)
    different = (*rival[:4], "Порт 849", 0.99)
    assert Observation(([p, q],), True).search("Порт 894") is None
    assert Observation(([p], [q]), False).search("Порт 894") is None
    assert Observation(([p], [q, rival]), True).search("Порт 894") is None
    assert Observation(([p], [q, different]), True).search("Порт 894").box == p[:4]
    for s in ("Порт 84", "Порт 8940", "Порт 849", "Порт -894", "Порт 89/4"):
        assert Observation(([p], [q]), True).search(s) is None
    for text, reject in (
        ("14 228,90", ("14 228,99", "-14228.90", "14 228,90 ₽", "14 228,9")),
        ("154-98", ("15-498", "15498", "154 98")),
    ):
        g = [(*p[:4], text, p[5])]
        for s in reject:
            assert match(g, s) is None
    assert match([(*p[:4], "144 000.90", 0.96)], "144000,90")
    assert match([p, rival], "Порт 894") is None


@pytest.mark.parametrize(
    "value", [None, False, "", "Я", "!!!", "ф " * 49, "x\r02", "AS\u202eB", {}, 1234]
)
def test_invalid_label(value):
    assert not supported(value)


def test_decode_flat_noise_dense_and_tilted_masks():
    flat = np.full((80, 120), 141, np.uint8)
    assert (contrast(flat) == 0).all()
    z = np.zeros((4, 40, 60), np.float32)
    z[0] -= 9
    assert decode(z) == ([], True)
    for j in range(2, 32, 4):
        z[0, j : j + 2, 5:50] = 6
    assert decode(z, limit=1) == ([], False)
    z[0] = -10
    for i in range(15, 45):
        y = int(15 + (i - 15) * 0.3)
        z[0, y : y + 2, i] = 6
        z[3, y : y + 2, i] = 0.3 / 0.45
    items, ok = decode(z)
    assert ok and len(items) == 1 and items[0].sine == pytest.approx(0.287, abs=0.03)
    box = items[0]
    assert box.h == pytest.approx(12) and box.cut(flat).shape[0] >= 12
    np.testing.assert_allclose(box.points().mean(0), [box.x, box.y], atol=1e-5)


def test_batched_odd_disjoint_crops():
    gray = np.arange(54 * 137, dtype=np.uint8).reshape(54, 137)
    picks = [Ribbon(68, 26, 49, 20, 1, 0, 0.95), Ribbon(131, 50, 14, 11, 1, 0, 0.9)]
    views = [surface(b.cut(gray, pad=0.2)) for b in picks]
    net = CaptionReader(MODELS / "window_lens.onnx")
    results = read(net, gray.shape, picks, views, lambda: False)
    assert len(results) == 2 and all(0 <= v[1] <= 1 for v in results)
    with pytest.raises(Cancelled):
        read(net, gray.shape, picks, views, lambda: True)
    assert read(net, gray.shape, [], [], lambda: False) == []


def stripe_for(text):
    z = np.full((2 * len(text) + 1, len(SYMBOLS) + 1), -15.0, np.float32)
    z[::2, 0] = 10.0
    for i, c in enumerate(text):
        z[2 * i + 1, INDEX[c]] = 10.0
    source = Ribbon(250, 76, 340, 18, 0.98, 0.199, 0.98)
    return collapse(source, (170, 500), z)


def test_semiglobal_alignment_uses_a_subregion_and_ignores_number_requests():
    text = "нижняя часть документа"
    transcript, confidence, row = stripe_for(text)
    assert transcript == text and confidence > 0.999
    left = row.align(pattern("Нижняя"))
    right = row.align(pattern("документа"))
    assert left.literal and right.literal
    assert left.box[2] < right.box[0] and left.box[1] < right.box[1]
    assert project(row.source, row.shape, 0, 1)[0] == pytest.approx(left.box[0])
    assert pattern("сумма 789") is None and pattern("123") is None
    assert pattern("42,09") is None and pattern("xy") is None


def test_complete_character_duplicates_and_alignment_scores():
    text = "заказы заказы"
    _caption, _, row = stripe_for(text)
    target = pattern("заказы")
    assert row.align(target).repeated
    view = Observation(([],), True, ([row],))
    assert view.search("Заказы") is None
    matrix = np.vstack((np.zeros((2, 3)), np.eye(3), np.zeros((1, 3))))
    start, end, value = span(matrix)
    assert (start, end) == (2, 5)
    assert value == pytest.approx(1.0)


def packet(frame, text="К отбору"):
    return {
        "cmd": "camera",
        "op": "inspect",
        "seq": 1,
        "repeat": False,
        "width": frame.shape[1],
        "height": frame.shape[0],
        "target": text,
        "rgb": base64.b64encode(np.ascontiguousarray(frame[:, :, ::-1])).decode(
            "ascii"
        ),
        "quad": None,
        "whole_frame": True,
    }


def test_camera_accepts_only_an_explicit_single_frame_preview(monkeypatch):
    frame = np.zeros((64, 106, 3), np.uint8)
    client = Camera(None, None)
    call = []

    class Spy:
        def locate(self, image, query, cancel):
            np.testing.assert_array_equal(image, frame)
            call.append(query)
            return LensHit((0.25, 0.42, 0.53, 0.57), "К отбору", 0.91, True)

    client.lens = Spy()

    def forbidden(*args, **kwargs):
        pytest.fail("External path requested")

    monkeypatch.setattr(client, "confirm", forbidden)
    monkeypatch.setattr(client, "read", forbidden)
    body = packet(frame)
    for unexpected in [
        {"whole_frame": 1},
        {"op": "watch"},
        {"op": "calibrate"},
        {"repeat": True},
        {"quad": []},
        {"quad": False},
        {"calibrated": True},
        {"filename": "x"},
        {"path": "y"},
        {"stream": 45},
        {"url": "file:///"},
    ]:
        with pytest.raises(ValueError):
            client.inspect({**body, **unexpected})
    assert client.inspect({**body, "target": "?!?"})["error"]
    with pytest.raises(Cancelled):
        client.inspect(body, lambda: True)
    assert not call
    result = client.inspect(body)
    assert call == ["К отбору"]
    assert result["objects"] == [
        {"label": "К отбору", "confidence": 0.91, "bbox": [0.25, 0.42, 0.53, 0.57]}
    ]
    assert not result["ocr"] and not result["quad"] and not result["error"]
    assert (
        not {"op", "safe", "click", "action", "stream", "target", "path"}
        & result.keys()
    )
    json.dumps(result, allow_nan=False)


def test_fail_closed_when_noise_or_detector_budget_is_exhausted(monkeypatch):
    lens = WindowLens()
    frame = np.full((260, 380, 3), 188, np.uint8)
    assert lens.locate(frame, "Открыть") is None
    with pytest.raises(Cancelled):
        lens.locate(frame, "Открыть", lambda: True)
    for bad in (frame.astype("f"), frame[:, 0], frame[:31], None):
        with pytest.raises(ValueError):
            lens.locate(bad, "Открыть")
    monkeypatch.setattr(lens.detector, "detect", lambda *_a, **_k: ([], False))
    monkeypatch.setattr(
        lens.panel, "find", lambda *_a: pytest.fail("No fallback on truncation")
    )
    view = lens.observe(frame)
    assert not view.complete and view.search("Открыть") is None


def test_aggregate_and_grade_checks():
    shape = (200, 300)
    tasks = [Query("Test", "name", (45, 30, 90, 89)), Query("Miss", "digit", None)]
    right = (0.2, 0.23, 0.3, 0.32)
    assert grade(tasks, [right, None], shape) == ["hit", "reject"]
    assert grade(tasks, [None, right], shape) == ["skip", "false"]
    assert grade(tasks, [(0.6, 0.7, 0.72, 0.85), None], shape) == ["wrong", "reject"]
    with pytest.raises(ValueError):
        grade(tasks, [(0.0, np.nan, 0.65, 0.83), None], shape)
    diff = paired({"original/lens": [1.0, 0.5], "original/inspect": [0.5, 0.5]})
    assert diff["original/inspect"]["mean"] == 0.25
    assert diff["original/inspect"]["better"] == 1


def test_real_windows_form_through_the_entire_camera_route_without_ppocr():
    from bench.window_lens_demo import preview

    results = list(preview())
    assert len(results) == 4
    assert [v[-1] for v in results] == ["hit", "hit", "reject", "reject"]
    assert all("ocr" in reply for _, _, reply, _ in results)


def test_two_sites_cannot_be_reinstated_by_alignment():
    _, _, stripe = stripe_for("накладная")
    first = (0.16, 0.19, 0.84, 0.71, "накладная", 0.99)
    second = (0.19, 0.8, 0.7, 0.9, "накладная", 0.98)
    assert (
        Observation(([first, second],), True, ([stripe],)).search("накладная") is None
    )
    assert Observation(([],), True, ([stripe], [stripe])).search("-накладная") is None
    assert Observation(([],), True, ([stripe],)).search("накладная").literal
    assert supported("12\xa0345,94")
    assert supported("123\u202f904,08")
