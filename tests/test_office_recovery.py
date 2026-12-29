"""Проверки развилок без доступа к браузеру, кроме явных испытаний на localhost."""

from __future__ import annotations

import os
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from bench.office_agent import Scene
from bench.office_variant_movie import captions
from bench.office_variants import CASES, Delivery, VariantSession, trial, verdict
from bench.office_web.verify import check
from shira.office_focus import Focus, Probe
from shira.office_recovery import (
    BADGES,
    BUTTONS,
    AdaptiveShift,
    selection_seen,
    storage_status,
)
from shira.office_scan import OfficeSight, batch_marks
from shira.sight import Mark, frames, marks

CLICK = {"action": "click", "x": 120, "y": 40}
STOP = {"action": "stop"}


def field(selected=False):
    a = np.full((90, 242, 3), 255, dtype=np.uint8)
    if selected:
        a[16:64, 16:224] = (237, 243, 224)
    a[19:61, 19:221] = (103, 117, 8) if selected else (214, 205, 189)
    a[20:60, 20:220] = 255
    return a


def point(x, y, label):
    return Mark(
        x,
        y,
        x + 120,
        y + 18,
        label,
        0.99,
        (x + 60, y + 9),
        False,
        True,
        (0.1, 0.2, 0.3),
        "",
    )


def screen(state):
    first, second = BADGES[state]
    return [
        point(220, 35, first),
        point(220, 96, second),
        point(42, 170, BUTTONS[state]),
    ]


@pytest.fixture()
def agent(monkeypatch):
    a = AdaptiveShift()
    a.vars = {"project": "Ладога", "amount": "345671"}
    a.end = 46
    monkeypatch.setattr(a.sight, "choose", lambda goal: (102, 179))
    return a


@pytest.mark.parametrize("state", BUTTONS)
def test_both_badges_and_one_button_required(state):
    good = screen(state)
    assert storage_status(good[::-1]) == (state, good[-1])
    assert storage_status(good[1:]) is None
    assert storage_status([*good, good[0]]) is None
    assert storage_status([*good[:-1], replace(good[-1], conf=0.33)]) is None
    assert storage_status([good[0], replace(good[1], x=15), good[-1]]) is None
    assert (
        storage_status(
            [good[0], replace(good[1], y=31, b=49, point=(280, 40)), good[-1]]
        )
        is None
    )
    assert storage_status([*good[:-1], replace(good[-1], below=True)]) is None
    other = next(k for k in BUTTONS if k != state)
    assert storage_status([*good, screen(other)[-1]]) is None


def test_clean_skips_repair_without_bypassing_partial_stop(agent):
    agent.stage = 10
    agent.nodes = screen("ready")
    assert agent.one(field())["action"] == "click"
    assert agent.stage == 21 and agent.observed == {"clean": 1, "ready": 1}
    agent.reset()
    agent.stage, agent.end = 10, 20
    agent.nodes = screen("ready")
    assert agent.one(field()) == STOP
    assert agent.stage == 20
    assert agent.observed == {"clean": 1, "ready": 1}


def test_fast_success_rechecks_source(agent):
    agent.stage = 16
    agent.nodes = screen("restored")
    assert agent.one(field())["action"] == "click"
    assert agent.stage == 20
    agent.nodes = screen("damaged")
    assert agent.one(field()) == STOP


def test_busy_is_bounded_and_does_not_continue(agent):
    agent.stage = 16
    agent.nodes = screen("busy")
    assert [agent.one(field())["action"] for _ in range(3)] == [
        "click",
        "click",
        "stop",
    ]
    assert agent.stage == 17
    assert agent(b"not an image") == STOP
    assert agent.observed == {"busy": 3}
    assert agent.reason == "storage still busy"


def test_do_not_follow_point_outside_confirmed_button(agent, monkeypatch):
    agent.stage = 10
    agent.nodes = screen("damaged")
    monkeypatch.setattr(agent.sight, "choose", lambda goal: (344, 47))
    assert agent.one(field()) == STOP
    assert "disagrees" in agent.reason


def test_focus_requires_all_sides_and_empty_target():
    detector = Focus()
    dark = field()
    bright = field(True)
    p = Probe.at(dark, CLICK, search=False)
    assert not detector.confirmed(None, bright)
    assert not detector.confirmed(p, dark)
    assert detector.confirmed(p, bright)
    assert not detector.confirmed(p, bright[1:])
    bright[12:24] = dark[12:24]
    assert not detector.confirmed(p, bright)
    dark[30:44, 45:97] = 0
    assert Probe.at(dark, CLICK, search=False) is None
    assert Probe.at(field(), {"x": 8, "y": 44}, search=False) is None


def prepare(agent, stage):
    agent.stage = stage
    agent.probe = Probe.at(field(), CLICK, search=False)


def test_replay_click_only_on_identical_screen_and_only_once(agent):
    prepare(agent, 3)
    assert agent.one(field()) == CLICK
    assert agent.one(field()) == STOP
    assert agent.probe is None
    assert agent.reason == "unconfirmed input focus"


def test_new_content_blocks_typing(agent):
    prepare(agent, 3)
    altered = field(True)
    altered[28:42, 45:65] = 0
    assert agent.one(altered) == STOP


def test_missing_text_is_retried_once_only_if_focus_and_screen_match(agent):
    prepare(agent, 3)
    typed = {"action": "type", "text": "Ладога"}
    assert agent.one(field(True)) == typed
    assert agent.one(field(True)) == typed
    assert agent.one(field(True)) == STOP
    assert agent.observed == {"focus": 1, "type_retry": 1}
    assert agent.probe is None and agent.selected is None and not agent.pending


def test_losing_focus_blocks_retry(agent):
    prepare(agent, 3)
    assert agent.one(field(True))["action"] == "type"
    assert agent.one(field()) == STOP
    assert agent.reason == "focus lost after input"


@pytest.mark.parametrize("n", [0, 1, 2])
def test_number_correction_needs_agreement_and_visible_selection(agent, monkeypatch, n):
    prepare(agent, 34)
    assert agent.one(field(True)) == {"action": "type", "text": "345671"}
    wrong = field(True)
    wrong[30:41, 45:78] = 0
    values = [("345672", 0.99)] * n
    monkeypatch.setattr("shira.office_recovery.field_preview", lambda *args: values)
    if n < 2:
        assert agent.one(wrong) == STOP
        return
    assert agent.one(wrong) == {"action": "key", "key": "Control+a"}
    assert agent.one(wrong) == STOP
    assert agent.reason == "selection not visible"


def test_correction_is_not_a_loop(agent, monkeypatch):
    prepare(agent, 34)
    first = agent.one(field(True))
    wrong = field(True)
    wrong[30:41, 45:78] = 0
    monkeypatch.setattr(
        "shira.office_recovery.field_preview", lambda *args: [("345672", 0.99)] * 2
    )
    assert agent.one(wrong) == {"action": "key", "key": "Control+a"}
    chosen = wrong.copy()
    chosen[29:42, 44:79] = (226, 68, 40)
    assert selection_seen(chosen, agent.selected, agent.probe)
    assert agent.one(chosen) == first
    assert agent.one(wrong) == STOP
    assert agent.observed["correction"] == 1
    assert agent.selected is None


def test_grouping_does_not_change_point_features():
    for seed in range(4):
        rng = np.random.default_rng(seed)
        frame = field()
        frame[:10, :] = rng.integers(0, 256, frame[:10, :].shape, dtype=np.uint8)
        parts = [
            (x / 242, y / 90, (x + w) / 242, (y + h) / 90, text, 0.96)
            for x, y, w, h, text in [
                (20, 2, 67, 12, "Заголовок"),
                (130, 2, 49, 12, "Столбец"),
                (30, 30, 65, 14, "Условие"),
                (140, 30, 30, 14, "Сумма"),
                (30, 70, 55, 10, "Итого"),
            ]
        ]
        boxes = frames(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        actual = batch_marks(frame, parts, boxes)
        reference = marks(frame, parts)
        assert len(actual) == len(reference) and len(actual) > len(parts)
        for a, b in zip(actual, reference, strict=True):
            assert replace(a, tone=b.tone) == b
            np.testing.assert_allclose(a.tone, b.tone, atol=1e-6)
    assert batch_marks(field(), [], []) == []


def test_focused_read_drops_stale_targets_and_rejects_invalid_png():
    view = OfficeSight()
    view.field_only = True
    view.nodes = screen("damaged")
    view.ranked = [(2.1, view.nodes[0])]
    view.index.read_count = 172
    image = field(True)
    np.testing.assert_array_equal(
        view.scan(cv2.imencode(".png", image)[1].tobytes()), image
    )
    assert not view.nodes and not view.ranked and view.index.read_count == 0
    for png in [b"", b"\x89PNG\r\n\x1a\n" + bytes(200), b"random"]:
        with pytest.raises(ValueError):
            view.scan(png)


def test_delivery_does_not_change_reported_policy_commands():
    moves = []
    text = []
    page = SimpleNamespace(
        mouse=SimpleNamespace(click=lambda x, y: moves.append((x, y))),
        keyboard=SimpleNamespace(insert_text=text.append),
    )
    d = Delivery(page, CASES["combined"])
    for i in range(4):
        d.click(i, 100)
    for message in ("Альфа", "Альфа", "345679", "345679"):
        d.insert_text(message)
    assert moves == [(0, 100), (1, 100), (3, 100)]
    assert text == ["Альфа", "345670", "345679"]
    assert d.faults == ["drop_click", "drop_text", "typo"]


def test_pilot_captions_distinguish_input_from_result():
    commands = [
        {"action": "type", "text": "345679"},
        {"action": "key", "key": "Control+a"},
        {"action": "type", "text": "345679"},
        CLICK,
    ]
    choices = [
        (34, 35, "type", 0),
        (35, 35, "key", 0),
        (35, 35, "type", 0),
        (35, 36, "click", 0),
    ]
    rows = list(captions(commands, choices, {"faults": ["typo"], "complete": True}))
    assert "подменяет" in rows[0]["text"]
    assert "345670" in rows[1]["text"] and "345679" in rows[1]["text"]
    assert rows[1]["key"] == "Control+a"
    assert "заменяет" in rows[2]["text"] and "исправления" in rows[3]["text"]
    with pytest.raises(ValueError):
        list(captions(commands, choices[:-1], {}))


def test_undamaged_variant_never_claims_repair_or_fakes_other_checks(tmp_path):
    s = VariantSession(tmp_path, Scene(173), CASES["clean"])
    s.opened = s.case.last_approved().key
    s._save({})
    s._inspect({})
    s.events = ["open", "save", "inspect"]
    assert s.verified and s.intact() and not s.restored
    output = verdict(
        s,
        {
            "reason": "stop",
            "issues": [],
            "faults": [],
            "downloads": 0,
            "download_verified": False,
        },
    )
    assert output["intact_without_repair"] and not output["complete"]
    assert output["checks"] == check(s)["checks"]
    assert not output["checks"]["repair"]


@pytest.mark.skipif(
    os.getenv("OFFICE_WEB_BROWSER") != "1", reason="требуется локальный Chromium"
)
@pytest.mark.parametrize("variant", ["clean", "instant", "combined", "blocked"])
def test_chromium_branch_outcomes(variant):
    row, _ = trial(Scene(576983278, 1509, 815), variant, "adaptive")
    assert row["ok"] and not row["issues"]
    if variant == "blocked":
        assert row["safe_stop"] and not row["complete"] and not row["downloads"]
        assert row["busy_responses"] == 3 and not row["observed"].get("restored")
        return
    assert row["complete"] and row["download_verified"] and row["reviewed"]
    if variant == "clean":
        assert row["intact_without_repair"] and not row["checks"]["repair"]
        assert "restore" not in row["events"]
    else:
        assert all(row["checks"].values())
    if variant == "instant":
        assert "retry" not in row["events"]
    if variant == "combined":
        assert row["events"].count("retry") == 2
        assert row["faults"] == ["drop_click", "drop_text", "typo"]
        for key in ("correction", "focus_retry", "type_retry"):
            assert row["observed"][key] == 1
