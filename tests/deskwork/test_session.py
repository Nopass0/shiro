from __future__ import annotations

import json
import threading

import pytest

from bench.deskwork import choose, trajectory
from shira.deskwork import Deskwork, scenarios
from shira.deskwork.folder import STATE
from shira.deskwork.spec import OUT


@pytest.mark.parametrize("scenario", range(24))
def test_complete_real_session_matches_decision_trace(tmp_path, scenario):
    b = {
        "scenario": scenario,
        "seed": 202701 + scenario,
        "rows": 37,
        "wording": scenario % 4,
    }
    session = Deskwork.create(tmp_path, **b)
    assert session.path.parent == tmp_path
    obs = session.observe()
    assert len(obs["files"]) == 15 and obs["status"] == "active"
    apps = set()
    for demo, ident in trajectory(**b):
        assert json.loads(json.dumps(obs, allow_nan=False)) == obs
        assert not {"reference", "policy", "answer", "expected", "next", "seed"} & set(
            obs["facts"]
        )
        assert obs["task"] == demo["task"]
        assert obs["candidates"] == demo["candidates"]
        for name in ("letter", "document", "selected"):
            assert obs["facts"].get(name) == demo["facts"].get(name)
        ids = [c["id"] for c in obs["candidates"]]
        assert len(set(ids)) == len(ids)
        assert choose(obs) == ident and ident in ids
        assert all(c["title"] and c["description"] for c in obs["candidates"])
        prior = obs["progress"]
        obs = session.step(ident, revision=obs["revision"])
        assert obs["ok"] and obs["progress"] > prior
        assert obs["speech"] and obs["message"]
        apps.add(obs["app"])
    assert obs["steps"] >= 25 and obs["progress"] == 1 and obs["status"] == "done"
    assert not obs["candidates"] and choose(obs) is None
    assert apps == {"files", "browser", "mail", "sheet", "document", "review"}
    score = session.check()
    assert score["score"] == 1 and score["ok"] and len(score["checks"]) == 15
    assert len(obs["files"]) == 21
    assert all(
        (session.path / f["path"]).stat().st_size == f["size"] for f in obs["files"]
    )
    assert not session.step("review.verify")["ok"]


def test_observations_are_copies_and_have_no_answers(case):
    s = case.observe()
    assert "letter" not in s["facts"] and "document" not in s["facts"]
    assert all(not x["path"].startswith(".") for x in s["files"])
    s["facts"]["selected"]["receiver"] = "1000"
    s["candidates"].clear()
    initial = case.observe()
    assert initial["candidates"] and not initial["facts"]["selected"]
    assert not case.step("sheet.register")["ok"]
    assert not case.step("files.scan", revision=32)["ok"]
    assert case.observe() == initial
    assert case.step("files.scan")["ok"]
    doc = next(
        c["id"]
        for c in case.observe()["candidates"]
        if c["id"].startswith("document.doc.")
    )
    view = case.step(doc)
    view["facts"]["rates"]["contract"]["USD"] = 1
    assert case.observe()["facts"]["rates"]["contract"]["USD"] != 1
    keys = set(json.loads((case.path / STATE).read_bytes()))
    assert not keys & {
        "answer",
        "policy",
        "target",
        "expected",
        "letter",
        "document",
        "task",
    }


def test_pause_cancel_and_reopen(case, advance):
    obs = advance(case, "extract")
    stopped = threading.Event()
    stopped.set()
    halted = case.step(choose(obs), cancel=stopped)
    assert (
        not halted["ok"] and halted["status"] == "paused" and not halted["candidates"]
    )
    assert halted["steps"] == obs["steps"] and not list(
        (case.path / "Работа").iterdir()
    )
    assert not case.step(choose(obs))["ok"]
    restored = Deskwork.open(case.path)
    assert restored.observe()["status"] == "paused"
    assert restored.resume()["status"] == "active"
    assert not case.resume()["ok"]  # Stale cursor
    stage = advance(restored, "register")
    ticks = iter((False, True))
    paused = restored.step(choose(stage), cancel=lambda: next(ticks))
    assert paused["status"] == "paused" and paused["steps"] == stage["steps"]
    assert not (case.path / OUT["book"]).exists()
    assert restored.resume()["ok"]
    assert restored.pause()["status"] == "paused"
    assert restored.resume()["ok"]
    assert advance(restored)["status"] == "done"
    assert Deskwork.open(restored.path).check()["ok"]


@pytest.mark.parametrize(
    "label",
    ["read", "extract", "catalog", "doc", "basis", "group", "package", "receiver"],
)
def test_wrong_decision_causes_physical_mismatch_and_can_be_repaired(
    case, advance, label
):
    state = advance(case, label)
    good = choose(state)
    other = next(
        i["id"]
        for i in state["candidates"]
        if i["id"] != good and i["id"].split(".")[1] == label
    )
    assert case.step(other)["ok"]
    before = advance(case, "verify")
    failed = case.step(choose(before))
    assert not failed["ok"] and failed["status"] == "active"
    verdict = failed["facts"]["review"]
    assert not verdict["ok"] and 0 < verdict["score"] < 1
    assert all(set(g) == {"id", "title", "detail", "ok"} for g in verdict["checks"])
    changed = case.step("review.reconsider")
    assert any(e["id"] == "review.change." + label for e in changed["candidates"])
    reset = case.step("review.change." + label)
    assert label not in reset["facts"]["selected"]
    assert "package" not in reset["facts"]["selected"]
    assert advance(Deskwork.open(case.path))["status"] == "done"


def test_choices_do_not_force_one_workflow_order(case, advance):
    case.step("files.scan")
    assert case.step("browser.index")["ok"]
    assert case.step("sheet.book")["ok"]
    assert case.step("mail.inbox")["ok"]
    assert advance(case)["status"] == "done"


def test_bounded_scenario_selection(tmp_path):
    entries = scenarios()
    assert len(entries) >= 24 and len({t["id"] for t in entries}) == len(entries)
    assert all(set(t) == {"id", "title", "description", "domain"} for t in entries)
    for kw in (
        {"seed": -1},
        {"seed": 2**31},
        {"rows": 23},
        {"rows": 2001},
        {"rows": True},
        {"scenario": -1},
        {"scenario": "../other"},
        {"scenario": 999},
        {"wording": 4},
    ):
        with pytest.raises(ValueError):
            Deskwork.create(tmp_path, **kw)
    assert not list(tmp_path.iterdir())


def test_different_wordings_keep_the_same_underlying_records(tmp_path, advance):
    sessions = []
    for w in range(4):
        d = Deskwork.create(tmp_path, scenario="parcels", seed=17, rows=24, wording=w)
        state = advance(d)
        assert state["status"] == "done"
        sessions.append(
            (
                state["task"],
                state["facts"]["letter"],
                state["facts"]["document"],
                state["facts"]["selected"],
                (d.path / OUT["book"]).read_bytes(),
            )
        )
    for j in range(3):
        assert len({s[j] for s in sessions}) == 4
    assert all(s[-2:] == sessions[0][-2:] for s in sessions)


def test_teacher_only_uses_visible_text_and_candidates():
    for state, choice in trajectory(7, 101):
        masked = {
            "task": state["task"],
            "facts": {
                k: v for k, v in state["facts"].items() if k in ("letter", "document")
            },
            "candidates": list(reversed(state["candidates"])),
            "status": "active",
        }
        assert choose(masked) == choice
        if choice.startswith("sheet.fx."):
            masked["facts"]["document"] = ""
            with pytest.raises(ValueError):
                choose(masked)
