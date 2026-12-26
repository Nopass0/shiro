"""Independent exercise rendering and safety checks. No native input or Wine needed."""

from __future__ import annotations

import base64
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from shira.needle import Needle

MODELS = Path(__file__).resolve().parents[1] / "models"
GOOD = (76, 213, 179)
WORD = (240, 242, 235)
SKY = (24, 32, 53)
QUERY = {"word": "ёлка", "phrase": "тёплая осень", "visual": None}
TARGET = (26, 54, 800, 122)


def ring(frame, box, colour):
    x, y, r, b = box
    frame[y : y + 3, x:r] = frame[b - 3 : b, x:r] = colour
    frame[y:b, x : x + 3] = frame[y:b, r - 3 : r] = colour


def number(frame, x, value):
    # Independent seven-segment typesetting of the visible page labels.
    digits = (
        "abcdef",
        "bc",
        "abdeg",
        "abcdg",
        "bcfg",
        "acdfg",
        "acdefg",
        "abc",
        "abcdefg",
        "abcdfg",
    )
    positions = (
        (2, 0, 8, 2),
        (10, 2, 2, 7),
        (10, 11, 2, 7),
        (2, 18, 8, 2),
        (0, 11, 2, 7),
        (0, 2, 2, 7),
        (2, 9, 8, 2),
    )
    for c in str(value)[::-1]:
        for stroke in digits[int(c)]:
            u, v, w, h = positions[ord(stroke) - ord("a")]
            frame[19 + v : 19 + v + h, x + u : x + u + w] = (165, 184, 210)
        x -= 16


@lru_cache
def font():
    for name in ("DejaVuSansMono.ttf", "consola.ttf", "LiberationMono-Regular.ttf"):
        try:
            return ImageFont.truetype(name, 19)
        except OSError:
            pass
    raise RuntimeError("Test requires a monospaced Cyrillic font")


@lru_cache
def line(value):
    image = Image.new("RGB", (len(value) * 13, 22), WORD)
    pen = ImageDraw.Draw(image)
    for j, char in enumerate(value):
        pen.text((6 + 13 * j, 16), char, font=font(), fill=(26, 36, 54), anchor="ms")
    return np.array(image)


def emblem(same):
    # A book-like icon independently drawn for testing. Its small top-right
    # binding differs by four pixels in all negative candidates.
    obj = np.full((51, 56, 3), SKY, np.uint8)
    obj[5:45, 8:49] = (253, 161, 89)
    obj[8:42, 11:46] = (201, 234, 246)
    obj[5:44, 27:29] = (248, 166, 69)
    for row in (12, 17, 22, 27, 32):
        obj[row : row + 2, 13:24] = (91, 122, 144)
        obj[row : row + 2, 32:43] = (91, 122, 144)
    if not same:
        obj[11:13, 35:37] = (248, 166, 69)
    return obj


def scene(mode="word", page=1, pages=1, hit=True, shift=0, query=None):
    query = query or QUERY[mode]
    image = np.full((832, 866, 3), (16, 23, 39), np.uint8)
    bg = SKY if mode == "visual" else WORD
    image[54:122, 26:800] = bg
    image[138:748, 26:800] = bg
    ring(image, TARGET, (246, 187, 89))
    ring(image, (26, 138, 800, 748), (104, 134, 184))
    number(image, 688, page)
    number(image, 782, pages)
    length = max(18, 604 // pages)
    start = 141 + (604 - length) * (page - 1) // max(1, pages - 1)
    image[start : start + length, 817:834] = GOOD
    if mode == "visual":
        image[63:114, 385:441] = emblem(True)
        image[199:250, 89:145] = emblem(False)
        image[588:639, 506:562] = emblem(False)
        left = 145 + shift * 11
        top = 310 + shift * 7
        image[top : top + 51, left : left + 56] = emblem(hit)
        location = (left + 1, top + 1, left + 56, top + 50)
    else:
        ref = line(query)
        image[77:99, 49 : 49 + ref.shape[1]] = ref
        for i, word in enumerate(
            (
                query + "а",
                "с" + query,
                query + "-дом",
                query.replace("ё", "е"),
                query + "_бар",
            )
        ):
            if word == query:
                continue
            text = line(word)
            y = 146 + i * 27
            image[y : y + 22, 49 : 49 + text.shape[1]] = text
        left = 49 + shift * 13
        top = 146 + (7 + shift) * 27
        if hit:
            image[top : top + 22, left : left + ref.shape[1]] = ref
        location = (left, top, left + ref.shape[1], top + 22)
    return image, location


def checked(frame, rect):
    new = frame.copy()
    ring(new, TARGET, GOOD)
    x, y, r, b = rect
    ring(new, (x - 2, y - 2, r + 2, b + 2), GOOD)
    return new


def snapshot(frame):
    ok, buf = cv2.imencode(
        ".png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1]
    )
    assert ok
    h, w = frame.shape[:2]
    return {
        "win": {
            "app": "ShiroNeedle.exe",
            "class": "ShiroNeedleLab",
            "handle": 128,
            "pid": 55,
            "rect": [-w, 17, 0, h + 17],
            "title": "Неизвестное окно",
        },
        "protected": False,
        "via": "PrintWindow",
        "focus": "none",
        "pixels": base64.b64encode(buf).decode("ascii"),
        "nodes": [
            {
                "role": "button",
                "label": "нажми на кнопку запуска",
                "box": [0.1, 0.1, 0.15, 0.15],
            }
        ],
    }


@pytest.fixture
def solver():
    return Needle(MODELS)


def assert_stopped(result):
    assert result["status"] in ("ask", "blocked")
    assert not result["found"] and "action" not in result and result["step"] == ""


@pytest.mark.parametrize("mode", QUERY)
@pytest.mark.parametrize("shift", (0, 3, 12))
def test_native_layout_follows_observed_slot_and_shape(solver, mode, shift):
    frame, box = scene(mode, shift=shift)
    before = frame.copy()
    result = solver.solve_rgb(frame)
    json.dumps(result, allow_nan=False)
    assert result["status"] == "ready" and result["step"] == "click", result
    assert result["kind"] == mode and result["visited"] == 1
    assert not result["found"] and result["move_match"] is None
    assert 0.95 <= result["confidence"] <= 1
    action = result["action"]
    assert action["proof"] == "needle" and action["op"] == 35 and not action["arg"]
    np.testing.assert_allclose(
        np.array(action["source_box"]) * [866, 832, 866, 832], box
    )
    np.testing.assert_allclose(
        np.array(action["target_box"]) * [866, 832, 866, 832], TARGET
    )
    np.testing.assert_array_equal(frame, before)
    complete = solver.solve_rgb(checked(frame, box), before=frame)
    assert complete["status"] == "done" and complete["move_match"] and complete["found"]
    assert "action" not in complete


@pytest.mark.parametrize("mode", QUERY)
def test_png_chain_with_window_frame_and_ignored_controls(solver, mode):
    last = None
    for page in (1, 2, 3):
        rgb, box = scene(mode, page, 3, page == 3, 2)
        shot = snapshot(np.pad(rgb, ((29, 5), (4, 4), (0, 0))))
        result = solver.solve(shot, before=last, mode=mode)
        assert result["status"] == "ready", result
        assert result["action"]["op"] == (34 if page < 3 else 35)
        assert result["step"] == ("scroll" if page < 3 else "click")
        assert result["visited"] == page and result["pages"] == 3
        assert result["move_match"] is (None if page == 1 else True)
        last = shot
    l, t, r, b = box
    x, y = result["action"]["point"]
    assert l < x * 874 - 4 < r and t < y * 866 - 29 < b
    done = snapshot(np.pad(checked(rgb, box), ((29, 5), (4, 4), (0, 0))))
    assert solver.solve(done, before=last)["found"]
    assert_stopped(solver.solve(done, before=last))


@pytest.mark.parametrize("mode", QUERY)
def test_no_match_only_after_full_contiguous_search(solver, mode):
    last = None
    for p in range(1, 7):
        frame, _ = scene(mode, p, 6, False)
        result = solver.solve_rgb(frame, before=last)
        if p < 6:
            assert result["step"] == "scroll" and result["action"]["op"] == 34, result
        last = frame
    assert result["status"] == "done" and result["reason"] == "not_found"
    assert result["visited"] == 6 and not result["found"] and "action" not in result


def test_1000_pages_distinct_even_when_scrollbar_has_not_moved(solver):
    first, _ = scene("phrase", 1, 1000, False)
    second, _ = scene("phrase", 2, 1000, False)
    np.testing.assert_array_equal(first[141:745, 817:834], second[141:745, 817:834])
    assert solver.solve_rgb(first)["step"] == "scroll"
    answer = solver.solve_rgb(second, before=first)
    assert answer["visited"] == 2 and answer["move_match"]
    assert solver.solve_rgb(second, before=second)["reason"] == "progress"


@pytest.mark.parametrize(
    "fault",
    (
        "missing",
        "layout",
        "progress",
        "wrong",
        "changed",
        "jump",
        "stale",
        "out_of_order",
    ),
)
def test_scroll_requires_unbroken_image_chain(solver, fault):
    first, _ = scene(page=1, pages=4, hit=False)
    second, _ = scene(page=2, pages=4, hit=False)
    assert solver.solve_rgb(first)["step"] == "scroll"
    if fault == "missing":
        solver.cancel()
    if fault == "layout":
        second = second[60:]
    if fault == "progress":
        second = first.copy()
    if fault == "wrong":
        second[141:745, 817:834] = GOOD
    if fault == "changed":
        second[80:85, 51:55] = 0
    if fault == "jump":
        second, _ = scene(page=3, pages=4, hit=False)
    if fault == "stale":
        first[300, 300] = 0
    if fault == "out_of_order":
        first = None
    result = solver.solve_rgb(second, before=first)
    assert_stopped(result)
    assert not result["move_match"]


@pytest.mark.parametrize(
    "fault",
    ("repeat", "red", "green_only", "other_hit", "different_body", "different_target"),
)
def test_click_requires_success_ring_and_unchanged_content(solver, fault):
    frame, rect = scene(shift=1)
    assert solver.solve_rgb(frame)["step"] == "click"
    after = checked(frame, rect)
    if fault == "repeat":
        after = frame.copy()
    elif fault == "red":
        ring(after, TARGET, (244, 115, 137))
    elif fault == "green_only":
        after = frame.copy()
        ring(after, TARGET, GOOD)
    elif fault == "other_hit":
        after = checked(frame, (260, 320, 322, 342))
    elif fault == "different_body":
        after[150:160, 100:103] = 0
    else:
        after[78:80, 53:61] = 0
    failed = solver.solve_rgb(after, before=frame)
    assert_stopped(failed)
    assert failed["move_match"] is False
    assert_stopped(solver.solve_rgb(checked(frame, rect), before=frame))


@pytest.mark.parametrize(
    "fault",
    (
        "class",
        "app",
        "handle",
        "pid",
        "password",
        "protected",
        "rect",
        "broken",
        "missing",
        "wrong_size",
    ),
)
def test_fail_closed_on_destination_or_png_mismatch(solver, fault):
    frame, _ = scene()
    shot = snapshot(frame)
    if fault in ("class", "app"):
        shot["win"][fault] = "SomethingElse"
    if fault in ("handle", "pid"):
        shot["win"][fault] = 0
    if fault == "password":
        shot["focus"] = "password"
    if fault == "protected":
        shot["protected"] = True
    if fault == "rect":
        shot["win"]["rect"] = []
    if fault == "broken":
        shot["pixels"] = "not PNG"
    if fault == "missing":
        del shot["pixels"]
    if fault == "wrong_size":
        shot["win"]["rect"][0] += 1
    assert_stopped(solver.solve(shot))


@pytest.mark.parametrize("field", ("handle", "pid", "rect"))
def test_handle_pid_and_window_position_cannot_change(solver, field):
    first = snapshot(scene(page=1, pages=2, hit=False)[0])
    second = snapshot(scene(page=2, pages=2)[0])
    assert solver.solve(first)["step"] == "scroll"
    if field == "rect":
        second["win"][field][0] += 10
        second["win"][field][2] += 10
    else:
        second["win"][field] += 1
    result = solver.solve(second, before=first)
    assert_stopped(result)
    assert result["reason"] == "window"


def test_cancel_before_and_during_search(solver):
    frame, _ = scene()
    assert solver.solve_rgb(frame, cancel=lambda: True)["reason"] == "cancelled"
    checks = iter((False, False, False, True))
    result = solver.solve_rgb(frame, cancel=lambda: next(checks, True))
    assert_stopped(result)
    assert result["reason"] == "cancelled"


def test_ambiguity_in_visual_search(solver):
    frame, _ = scene("visual")
    frame[199:250, 89:145] = emblem(True)
    result = solver.solve_rgb(frame)
    assert_stopped(result)
    assert result["reason"] == "ambiguous"


def test_model_required_even_on_empty_page(tmp_path):
    frame, _ = scene(hit=False)
    result = Needle(tmp_path).solve_rgb(frame)
    assert_stopped(result)
    assert result["reason"] == "model"


def test_neural_verifier_can_veto_a_pixel_candidate(solver):
    class Stub:
        def run(self, names, feed):
            n = len(feed["rgb"])
            return [np.zeros((n, 1)), np.ones((n, 1)) * 8]

    solver.net = Stub()
    result = solver.solve_rgb(scene()[0])
    assert_stopped(result)
    assert result["reason"] == "uncertain"


def test_explicit_query_and_mode_must_be_checked(tmp_path):
    class StubOCR:
        @staticmethod
        def read(image, boxes):
            return [("ёлка", 0.99)]

    solver = Needle(MODELS, tmp_path)
    solver.ocr = StubOCR()
    rgb, _ = scene()
    assert solver.solve_rgb(rgb, query="ёлка")["step"] == "click"
    assert "ёлка" not in repr(solver._pending)
    assert solver.solve_rgb(rgb, query="елка")["reason"] == "query"
    assert Needle(MODELS).solve_rgb(rgb, query="ёлка")["reason"] == "ocr"
    assert solver.solve_rgb(rgb, mode="visual")["reason"] == "mode"
    assert solver.solve_rgb(scene("visual")[0], query="137")["reason"] == "query"


def test_masked_occluded_and_oversized_frames(solver):
    frame, _ = scene()
    frame[200:685, 49:731] = 0
    assert solver.solve_rgb(frame)["reason"] == "obscured"
    for value in (
        None,
        False,
        [],
        frame.astype(np.float32),
        frame[:, :, 0],
        np.zeros((100, 4097, 3), np.uint8),
    ):
        assert_stopped(solver.solve_rgb(value))
