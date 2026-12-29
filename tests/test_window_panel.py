"""Offline camera geometry and target verification. No access to any device."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from bench.window_panel_demo import packet, run, screen_image
from bench.window_photo import FIXTURES, MODELS, VISION
from shira.camera import Camera, Cancelled, Readings
from shira.panel import decode, polygon
from shira.window_caption import WindowCaption, choose, full_match, supported
from shira.window_panel import HIDDEN, WIDTH, WindowPanel, _peaks, candidates, scores

cv2.setNumThreads(1)


def form():
    return screen_image(cv2.imread(str(FIXTURES / "page-1-before.png")))


def test_subpixel_votes_include_independent_modes():
    panel = WindowPanel()
    frame = form()
    maps = panel.panel.maps(frame)
    original, mass = decode(maps)
    peaks, _, weights, valid = _peaks(maps[:4])
    assert valid[:, 0].all()
    np.testing.assert_allclose(peaks[:, 0], original, atol=1e-6)
    np.testing.assert_allclose(weights[:, 0], mass, atol=1e-6)
    q, x = candidates(frame, maps)
    assert 1 <= len(q) <= 81 and x.shape == (len(q), WIDTH)
    assert all(polygon(v).shape == (4, 2) for v in q)
    probabilities = scores(panel.weights, x)
    assert np.isfinite(probabilities).all() and np.all(
        (probabilities >= 0) & (probabilities <= 1)
    )
    assert panel.weights["w"].shape == (WIDTH, HIDDEN)


def test_corrupt_dimensions_refuse_loading(tmp_path):
    with np.load(MODELS / "window_panel.npz", allow_pickle=False) as data:
        weights = dict(data)
    weights["scale"] = weights["scale"][:-1]
    np.savez(tmp_path / "window_panel.npz", **weights)
    with pytest.raises(ValueError, match="invalid panel"):
        WindowPanel(tmp_path, panel=object())


def test_no_confident_group_on_empty_frame():
    empty = np.zeros((480, 720, 3), np.uint8)
    panel = WindowPanel()
    assert panel.find(empty) is None
    with pytest.raises(Cancelled):
        panel.find(empty, lambda: True)
    flat = np.zeros((5, 40, 64), np.float32)
    assert panel.check_maps(empty, flat) is None


def test_cancelled_search_forgets_every_cached_crop():
    frame = form()
    reader = WindowCaption()
    q = np.float32([[0.1, 0.1], [0.9, 0.2], [0.9, 0.8], [0.1, 0.9]])
    counter = 0

    def cancel():
        nonlocal counter
        counter += 1
        return counter > 6

    with pytest.raises(Cancelled):
        reader.observe(frame, q, cancel)
    assert not reader.index.cache and reader.index.last is None


def test_unique_across_scales_and_similar_numeric_ambiguity():
    p = (0.2, 0.3, 0.4, 0.37, "Atlas 42", 0.99)
    alias = (0.21, 0.31, 0.4, 0.36, "ATLAS 42", 0.97)
    duplicate = (0.21, 0.60, 0.4, 0.66, "Atlas 42", 0.94)
    similar = (*duplicate[:4], "AtIas 42", 0.69)
    other = (*duplicate[:4], "Atlas 420", 0.99)
    assert choose("Atlas 42", [[p, other], [alias]]).item == p
    assert choose("Atlas 42", [[p], [duplicate]]).ambiguous
    assert choose("Atlas 42", [[p], [similar]]).ambiguous
    assert choose("Atlas 42", [[other], [other]]).item is None
    assert full_match("Atlas 42", [p, duplicate]).ambiguous
    assert full_match("Atlas 42", [p, similar]).ambiguous
    assert full_match("Atlas 42", [other]).item is None
    assert full_match("Atlas 42", [p]).item == p
    clipped = Readings([None] * 220)
    clipped.append(p)
    assert full_match("Atlas 42", clipped).item is None
    assert not supported("№ 42") and supported("Сводная таблица")
    assert not supported("Файл.txt") and not supported("ф" * 33)


def test_duplicate_or_superseded_do_not_fall_back(tmp_path):
    client = Camera(None, tmp_path)
    q = np.float32([[0.1, 0.1], [0.9, 0.2], [0.9, 0.8], [0.1, 0.9]])
    ask = packet(form(), "Atlas 42")
    ask["quad"] = q.tolist()
    with pytest.raises(Cancelled):
        client.inspect(ask, lambda: True)
    client.read = lambda *_: [
        (0.1, 0.2, 0.3, 0.4, "Atlas 42", 0.99),
        (0.1, 0.6, 0.3, 0.8, "Atlas 42", 0.99),
    ]
    answer = client.inspect(ask)
    assert answer["objects"] == [] and answer["ocr"] == ""
    assert "несколько" in answer["text"]
    ask["target"] = "?!"
    assert "буквами" in client.inspect(ask)["error"]


@pytest.mark.skipif(
    not (VISION / "det.onnx").is_file(), reason="local PP-OCR bundle required"
)
def test_real_local_camera_path_on_owned_win32_forms():
    answers = run(None)
    assert [r["result"] for r in answers] == ["hit", "hit", "hit", "skip", "skip"]
    for row in answers:
        response = row["response"]
        assert response["error"] is None
        assert response["ocr"] in ("", row["query"])
        assert "safe" not in response and "action" not in response
        assert len(response["objects"]) <= 1
