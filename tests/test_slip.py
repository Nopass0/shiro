"""Slip recovery is tested from generated RGB buffers only. No OS input."""

from __future__ import annotations

from pathlib import Path

import pytest

from bench.drag import MODES, case_for, snapshot, unframe, with_frame
from shira import drag
from shira.boards import Boards

MODELS = Path(__file__).resolve().parents[1] / "models"


def active():
    return False


def puzzle(kind="puzzle"):
    case, _ = case_for(kind, 3, 13091, 0, True)
    case.shape = (832, 866)
    if case.reference:
        x, _, right, _ = case.reference
        case.reference = (x, 130, right, 424)
    return case


def trainer(case, placed=(), *, refused=False):
    rgb = case.render(placed)
    panel = (29, 39, 61)
    rgb[:88] = panel
    rgb[88:90] = (17, 23, 38)
    # Independent rendering of the light in bench/windows/blocks.c.
    if refused:
        rgb[26:46, 460:480] = (255, 126, 108)
        rgb[29:38, 468:472] = panel
        rgb[40:43, 468:472] = panel
        rgb[29:43, 490:609] = (255, 150, 135)
        top = 579 if case.kind == "cards" else 528
        rgb[top + 68 : top + 81, 650:720] = (255, 150, 135)
        rgb[top + 174 : top + 188, 572:750] = (236, 242, 255)
    else:
        rgb[26:46, 460:480] = (103, 139, 181)
        rgb[35:37, 464:476] = panel
    return rgb


def shot(rgb):
    return snapshot(with_frame(rgb)) | {"via": "RGB"}


def selected(case, action):
    p = unframe({"start": action["point"], "end": action["end"]}, case.render())
    a, b = case.identify(p)
    assert a is not None and a == b
    return a


@pytest.fixture(scope="module")
def matcher():
    return drag.Drag(MODELS)


@pytest.fixture()
def boards(matcher):
    service = Boards(MODELS)
    service.matcher = matcher
    yield service
    service.reset()


@pytest.mark.parametrize("kind", MODES)
def test_positive_refusal_is_recalculated_once_and_then_progresses(boards, kind):
    case = puzzle(kind)
    begin = boards.begin(shot(trainer(case)), kind, active)
    assert begin["status"] == "confirm" and begin["board"]["retry"] is False
    pair = begin["action"]
    failed = boards.advance(shot(trainer(case, refused=True)), active)
    assert failed["status"] == "confirm" and failed["silent"] is True
    assert failed["board"]["retry"] is True
    assert failed["board"]["left"] == 9 and failed["board"]["placed"] == 0
    for key in ("op", "proof", "point", "end", "source_box", "target_box"):
        assert pair[key] == failed["action"][key]
    moved = selected(case, failed["action"])
    success = boards.advance(shot(trainer(case, [moved])), active)
    assert success["status"] == "confirm" and success["board"]["retry"] is False
    assert success["board"]["placed"] == 1 and success["board"]["left"] == 8
    second = boards.advance(shot(trainer(case, [moved], refused=True)), active)
    assert second["status"] == "ask" and "action" not in second
    assert boards.prev is None and boards.matcher._previous is None


def test_mid_series_retry_allows_completion_and_scrubs_state(boards):
    case = puzzle("cards")
    history = []
    current = boards.begin(shot(trainer(case)), "cards", active)
    for i in range(9):
        if i == 3:
            current = boards.advance(shot(trainer(case, history, refused=True)), active)
            assert current["board"]["retry"] is True and current["board"]["left"] == 6
        move = selected(case, current["action"])
        assert move not in history
        history.append(move)
        current = boards.advance(shot(trainer(case, history)), active)
        assert not current["board"]["retry"] and current["board"]["placed"] == i + 1
    assert current["status"] == "done" and current["board"]["left"] == 0
    assert (
        not boards.retried and boards.prev is None and boards.matcher._previous is None
    )


def test_no_second_retry_on_unchanged_or_repeated_marker(boards):
    case = puzzle()
    before = shot(trainer(case))
    after = shot(trainer(case, refused=True))
    boards.begin(before, "auto", active)
    response = boards.advance(after, active)
    assert response["board"]["retry"]
    for frame in (after, before, after):
        r = boards.advance(frame, active)
        assert r["status"] == "ask" and "action" not in r


@pytest.mark.parametrize(
    "changed",
    [
        "same",
        "legend",
        "partial",
        "marker_shift",
        "title",
        "source",
        "target",
        "reference",
        "gap",
        "seed",
        "frame",
    ],
)
def test_each_unexpected_change_stops_the_series(boards, changed):
    case = puzzle()
    old = trainer(case)
    new = trainer(case, refused=True)
    if changed == "same":
        new = old.copy()
    elif changed == "legend":
        new[26:46, 460:480] = old[26:46, 460:480]
    elif changed == "partial":
        new[34, 468] = (255, 126, 108)
    elif changed == "marker_shift":
        new[26:46, 460:480] = old[26:46, 460:480]
        new[26:46, 461:481] = trainer(case, refused=True)[26:46, 460:480]
    elif changed == "title":
        new[14, 72, 0] ^= 1
    elif changed == "seed":
        new[40, 745, 0] ^= 1
    elif changed == "gap":
        new[454, 416, 2] ^= 1
    elif changed == "frame":
        new[88, 15, 2] ^= 1
    else:
        x, y, _, _ = {
            "source": case.sources[-1],
            "target": case.targets[3],
            "reference": case.reference,
        }[changed]
        new[y + 13, x + 13, 1] ^= 1
    assert boards.begin(shot(old), "puzzle", active)["status"] == "confirm"
    current = shot(new)
    if changed == "same":
        current["win"]["title"] = "Перенос не принят"
    result = boards.advance(current, active)
    assert result["status"] == "ask" and "action" not in result
    assert boards.prev is None


@pytest.mark.parametrize(
    "key,value",
    [
        ("handle", 12345),
        ("pid", 321),
        ("app", "Other.exe"),
        ("class", "Other"),
        ("focus", "password"),
        ("protected", True),
        ("via", "OCR"),
        ("nodes", [{"text": "Перенос не принят"}]),
    ],
)
def test_foreign_or_unverified_window_cannot_retry(boards, key, value):
    case = puzzle()
    start = shot(trainer(case))
    refused = shot(trainer(case, refused=True))
    if key in refused["win"]:
        refused["win"][key] = value
    else:
        refused[key] = value
    assert boards.begin(start, "auto", active)["status"] == "confirm"
    result = boards.advance(refused, active)
    assert result["status"] == "ask" and "action" not in result


def test_retry_requires_previous_proposal_native_screens_and_opt_in(matcher):
    case = puzzle()
    before = trainer(case)
    after = trainer(case, refused=True)
    old, new = shot(before), shot(after)
    matcher.reset()
    assert not matcher.solve(new, before=old, allow_retry=True)["pairs"]
    assert matcher.solve(old)["pairs"]
    assert not matcher.solve(new, before=old)["pairs"]
    assert matcher.solve_rgb(before)["pairs"]
    assert not matcher.solve_rgb(after, before=before)["pairs"]
    assert matcher.solve(old)["pairs"]
    actual = matcher.solve(new, before=old, allow_retry=True)
    assert (
        actual["retry"] is True
        and actual["move_match"] is False
        and actual["placed_match"] is True
    )


def test_native_cache_is_bound_to_exact_old_encoding_and_released_on_cancel(
    matcher, monkeypatch
):
    case = puzzle()
    frame = trainer(case)
    old = shot(frame)
    decode = drag._decode
    calls = []

    def count(screen):
        calls.append(screen)
        return decode(screen)

    monkeypatch.setattr(drag, "_decode", count)
    first = matcher.solve(old)
    index = case.identify(unframe(first["pairs"][0], frame))[0]
    updated = shot(trainer(case, [index]))
    assert matcher.solve(updated, before=old)["move_match"]
    assert len(calls) == 2
    matcher.solve(old)
    altered = frame.copy()
    altered[710, 620, 1] ^= 1
    refusal = shot(trainer(case, refused=True))
    result = matcher.solve(refusal, before=shot(altered), allow_retry=True)
    assert not result["pairs"] and not result["retry"]
    matcher.solve(old)
    result = matcher.solve(refusal, before=old, cancel=lambda: True, allow_retry=True)
    assert (
        result["status"] == "blocked"
        and not result["pairs"]
        and matcher._previous is None
    )


def test_recalculation_must_recover_the_same_pair(boards, monkeypatch):
    case = puzzle()
    assert boards.begin(shot(trainer(case)), "auto", active)["status"] == "confirm"
    pairs = drag._pairs
    monkeypatch.setattr(drag, "_pairs", lambda scene: list(reversed(pairs(scene))))
    answer = boards.advance(shot(trainer(case, refused=True)), active)
    assert answer["status"] == "ask" and "action" not in answer


def test_no_retry_after_timeout_reset_or_cancellation(boards):
    case = puzzle()
    before, refusal = shot(trainer(case)), shot(trainer(case, refused=True))
    for mode in ["timeout", "reset", "cancel"]:
        boards.begin(before, "puzzle", active)
        if mode == "timeout":
            boards.at = -200.0
        if mode == "reset":
            boards.reset()
        answer = boards.advance(refusal, lambda mode=mode: mode == "cancel")
        assert (
            answer["status"] == "ask" and boards.prev is None and "action" not in answer
        )
