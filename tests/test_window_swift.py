"""Single-frame camera perturbations, with no webcam or raw downloads required."""

from collections import Counter

import cv2
import numpy as np
import pytest

from bench.window_lens_eval import Query, forms, grade
from bench.window_swift_cache import registry
from bench.window_swift_eval import (
    CHANGES,
    TRAJECTORY,
    paired,
    perturb,
    point,
    selected,
    stability,
)


def test_second_holdout_disjoint_and_without_test_images():
    rows = dict(registry())
    assert len(rows) == 251
    assert sum("corners" in row for row in rows.values()) == 236
    assert sum("text" in row for row in rows.values()) == 83
    assert sum(len(row.get("text", [])) for row in rows.values()) == 174
    tracks = selected("test")
    assert Counter(domain for domain, key in tracks) == {
        "original": 24,
        "projection": 24,
    }
    assert (
        sum(len(rows[key]["text"]) for domain, key in tracks if domain == "original")
        == 40
    )


@pytest.mark.parametrize("mode", CHANGES)
@pytest.mark.parametrize("step", range(len(TRAJECTORY)))
def test_back_map_recovers_unshifted_mark(mode, step):
    h, w = 337, 779
    frame = np.zeros((h, w, 3), np.uint8)
    cv2.circle(frame, (512, 129), 6, (255, 255, 255), -1)
    before = frame.copy()
    transformed, inv = perturb(frame, mode, step)
    np.testing.assert_array_equal(frame, before)
    assert transformed.shape == frame.shape and transformed.dtype == np.uint8
    yy, xx = np.nonzero(transformed[:, :, 0] > 205)
    x, y = xx.mean() / (w - 1), yy.mean() / (h - 1)
    box = x - 0.01, y - 0.01, x + 0.01, y + 0.01
    np.testing.assert_allclose(point(box, frame.shape, inv), [512, 129], atol=0.42)
    assert grade(
        [Query("patch", "source", (511, 128, 513, 130))], [box], frame.shape, inv
    ) == ["hit"]
    if mode != "jitter":
        assert np.median(transformed) > 0 and transformed.min() < 10


def test_glare_only_fixed_camera_and_glare_plus_jitter():
    board, _ = next(forms("dev"))
    white, identity = perturb(board, "glare", 0)
    assert np.all(white >= board)
    np.testing.assert_array_equal(identity, np.eye(3))
    shifted, back = perturb(board, "jitter", 0)
    both, combined = perturb(board, "both", 0)
    np.testing.assert_array_equal(combined, back)
    assert np.all(both >= shifted)
    with pytest.raises(ValueError):
        perturb(board, "other", 0)


def test_drift_only_counts_pairs_found_in_the_right_place():
    tasks = [
        Query("One", "source", (5, 2, 20, 19)),
        Query("Two", "source", (50, 2, 89, 39)),
        Query("Not here", "stress", None),
    ]
    left = (0.05, 0.01, 0.15, 0.19)
    right = (0.60, 0.01, 0.69, 0.19)
    series = [
        (["hit", "hit", "reject"], [left, right, None], np.eye(3)),
        (["hit", "wrong", "reject"], [left, left, None], np.eye(3)),
        (["hit", "skip", "false"], [left, None, right], np.eye(3)),
    ]
    counts, drift = Counter(), []
    stability(tasks, series, (51, 101, 3), counts, drift)
    assert counts == {
        "targets": 2,
        "wrong_once": 1,
        "stable": 1,
        "never": 0,
        "mixed": 1,
        "base_hit": 2,
        "dropped_pairs": 2,
    }
    assert drift == [0.0, 0.0]
    scores = {
        d + "/" + k: [p] * 5
        for d in ("original", "projection")
        for k, p in (("swift", 0.75), ("ribbon", 0.5))
    }
    for values in paired(scores).values():
        assert values["low"] == values["high"] == 0.25
        assert values["better"] == 5 and values["worse"] == 0


def test_read_held_windows_forms_and_fresh_queries():
    from shira.camera import Cancelled
    from shira.window_swift import SwiftLens

    net = SwiftLens()
    board, tasks = next(forms("dev"))
    snapshot = net.observe(board)
    boxes = []
    for task in tasks:
        result = snapshot.search(task.text)
        boxes.append(result.box if result else None)
    scores = grade(tasks, boxes, board.shape)
    assert scores.count("hit") >= 8 and scores.count("reject") == 5
    assert "wrong" not in scores and "false" not in scores
    with pytest.raises(Cancelled):
        net.observe(board, lambda: True)
    assert net.locate(np.full_like(board, 251), tasks[0].text) is None
    with pytest.raises(ValueError):
        net.observe(board[:, :, 0])


def test_retry_honours_cancel_and_never_reconstructs_a_number(monkeypatch):
    from shira import window_swift as swift
    from shira.camera import Cancelled
    from shira.window_lens import Observation

    def unexpected(*args, **kwargs):
        pytest.fail("A numeric query or incomplete frame triggered retry")

    monkeypatch.setattr(swift, "candidates", unexpected)
    frame = swift.Frame(Observation(([],), True), None, None, None, lambda: False)
    for word in ("112 300,00", "Груз 912", "___", None):
        assert frame.search(word) is None
    short = swift.Frame(Observation((), False), None, None, None, lambda: False)
    assert short.search("Утверждено") is None
    cancelled = swift.Frame(frame.base, None, None, None, lambda: True)
    with pytest.raises(Cancelled):
        cancelled.search("Груз")


def test_retry_never_resurrects_two_matching_sites():
    from types import SimpleNamespace as NS

    from shira.window_lens import Observation
    from shira.window_swift import MAX_REGIONS, candidates

    def site(i, score=0.75, repeated=False):
        hit = NS(
            box=(0.2, 0.1 + i * 0.1, 0.4, 0.16 + i * 0.1),
            score=score,
            repeated=repeated,
        )
        return NS(source=i, align=lambda _: hit)

    def run(*stripes):
        return candidates(Observation((), True, (stripes,)), None)

    assert run(site(1), site(1)) == [1]
    assert run(site(1), site(2)) == []
    assert run(site(1, repeated=True)) == []
    assert run(*(site(i, 0.4) for i in range(MAX_REGIONS + 1))) == []


def test_lit_quad_requires_visible_boundary_and_single_site():
    from shira.window_swift import lit_screen

    gray = np.zeros((360, 723), np.uint8)
    q = np.int32([[55, 96], [291, 55], [324, 269], [34, 292]])
    cv2.fillConvexPoly(gray, q, 239)
    found = lit_screen(gray)
    assert found is not None
    np.testing.assert_allclose(found * [722, 359], q, atol=6.0)
    cv2.fillConvexPoly(gray, q + [360, 0], 210)
    assert lit_screen(gray) is None
    assert lit_screen(np.full_like(gray, 209)) is None


def test_no_majority_can_overrule_a_conflicting_identifier_at_the_same_site():
    from shira.window_lens import LensHit, Observation
    from shira.window_swift import verified

    answer = LensHit((0.11, 0.21, 0.31, 0.28), "маршрут 936", 0.98, True)
    item = (*answer.box, answer.text, 0.97)
    conflict = (*answer.box, "маршрут 938", 0.99)
    view = Observation(([item], [conflict], [item], [item]), True)
    assert verified(answer, "Маршрут 936", view) is None
    other = (0.11, 0.71, 0.31, 0.78, "маршрут 938", 0.99)
    view = Observation(([item], [other], [item], [item]), True)
    assert verified(answer, "Маршрут 936", view) is answer
    short = LensHit(answer.box, "some", 0.99, False)
    assert verified(short, "Some", view) is None
    uncertain = LensHit(answer.box, "пример", 0.95, False)
    assert verified(uncertain, "ПРИМЕР", view, retry=True) is None


def test_denied_dense_scene_is_never_truncated(monkeypatch):
    from shira.window_ribbon import RibbonDetector
    from shira.window_swift import MAX_LINES, SwiftDetector

    counts = []

    def fake(self, gray, cancel, *, limit):
        counts.append(limit)
        return [], False

    monkeypatch.setattr(RibbonDetector, "detect", fake)
    decoder = object.__new__(SwiftDetector)
    for count in (192, 20, 500):
        assert decoder.detect(None, limit=count) == ([], False)
    assert counts == [MAX_LINES, 20, MAX_LINES]


def test_short_fuzzy_word_inside_another_word_is_not_a_button():
    from types import SimpleNamespace as NS

    from shira.window_lens import LensHit, Observation
    from shira.window_swift import verified

    answer = LensHit((0.04, 0.16, 0.18, 0.22), "send", 0.98, False)

    def group(boundary):
        span = NS(
            box=answer.box, raw="send", score=0.95, repeated=False, boundary=boundary
        )
        return [NS(align=lambda _: span)]

    yes, no = group(True), group(False)
    for stripes in ((no, yes, yes, yes), (yes, no, yes, yes), (yes, yes)):
        view = Observation(([],), True, stripes)
        assert verified(answer, "Send", view, retry=True) is None
    view = Observation(([],), True, (yes, yes, yes, yes))
    assert verified(answer, "Send", view, retry=True) is answer


def test_explicit_preview_can_only_withdraw_after_new_contradictory_evidence():
    from shira.window_lens import LensHit, Observation
    from shira.window_swift import allow_preview

    exact = LensHit((0.11, 0.21, 0.31, 0.28), "рейс 295", 0.99, True)
    site = (*exact.box, exact.text, 0.99)
    conflict = (*exact.box, "рейс 296", 0.997)
    query = "Рейс 295"
    assert not allow_preview(
        Observation(([site], [site], [conflict], [conflict]), True), query, exact
    )
    repeated = (*site[:4], "рейс 295 рейс 295", 0.98)
    other = (0.11, 0.61, 0.4, 0.71, "ранний рейс 295, вечерний рейс 793", 0.98)
    for row in (repeated, other):
        assert not allow_preview(Observation(([site], [row]), True), query, exact)
    suffix = (*other[:4], "Рейс 2951", 0.98)
    larger = (0.03, 0.18, 0.81, 0.33, "Рейс 295 забронирован", 0.98)
    assert allow_preview(Observation(([site], [suffix], [larger]), True), query, exact)
    assert not allow_preview(Observation(([site],), False), query, exact)
    assert not allow_preview(Observation(([site],), True), query, None)


def test_single_digit_never_opens_camera_decoder_and_any_new_duplicate_withdraws():
    from shira.window_lens import LensHit, Observation
    from shira.window_swift import PreviewLens, allow_preview

    engine = object.__new__(PreviewLens)
    assert engine.locate(None, "8") is None
    answer = LensHit((0.23, 0.36, 0.45, 0.44), "50x", 0.93, True)
    item = (*answer.box, "50x", 0.92)
    second = (0.03, 0.70, 0.22, 0.84, "50x 12x", 0.88)
    assert not allow_preview(
        Observation(([item], [item], [second]), True), "50x", answer
    )
