"""End-to-end virtual controls use the same numeric planner as real proposals."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench.actions import CASES, CHAIN, evaluate
from shira.actions import Actions
from shira.goals import order_of
from shira.memory import Memory
from shira.plan_tokens import Goal, Op, Scene, State, Step
from shira.router import Decision
from shira.sandbox import MailDemo

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def service():
    memory = Memory()
    yield Actions(ROOT / "models", ROOT / ".local/models", memory)
    memory.close()


@pytest.fixture
def actions(service):
    service.cancel()
    return service


@pytest.mark.parametrize(
    ("request_text", "days"),
    [
        ("Сначала покажи непрочитанные письма", ["08", "19", "12", "21", "10"]),
        ("Отсортируй письма по отправителю", ["08", "10", "21", "19", "12"]),
        ("Расположи письма по дате", ["21", "19", "12", "10", "08"]),
    ],
)
def test_mail_order_changes_only_the_order(actions, request_text, days):
    result = actions.begin(request_text, demo=True)
    json.dumps(result, allow_nan=False)
    assert result["status"] == "done" and "action" not in result
    info = result["demo"]
    assert info["verified"]
    assert sorted(info["before"]) == sorted(info["after"])
    assert [line.split()[1][:2] for line in info["after"]] == days
    assert result["steps"] == info["steps"] and len(result["steps"]) == 4
    assert [p[0][0] for p in result["trace"]] == [9, 2, 2, 11, 26]


def test_demo_search_draft_and_follow_up(actions):
    reverse = actions.begin("Отсортируй почту по дате от старых к новым", demo=True)
    assert reverse["status"] == "ask" and "action" not in reverse
    result = actions.begin("Отсортируй почту", demo=True)
    assert result["status"] == "ask" and not result["demo"]["verified"]
    reply = actions.begin("по отправителю")
    assert reply["demo"]["verified"] and reply["demo"]["order"] == "По отправителю"
    query = actions.begin("найди в почте «Гостиница»", demo=True)
    assert len(query["demo"]["after"]) == 1
    assert "Борис" in query["demo"]["after"][0]
    assert not actions.begin("найди в почте «Ялта»", demo=True)["demo"]["after"]
    draft = actions.begin("создай черновик «Обновила смету»", demo=True)
    assert draft["demo"]["draft"] == "Обновила смету"
    assert all("отправить" not in s.lower() for s in draft["demo"]["steps"])
    assert "action" not in actions.begin("открой проводник", demo=True)


def test_demo_isolated_from_real_screen_and_cancellable(actions):
    assert actions.begin("Открой браузер")["status"] == "confirm"
    assert "action" not in actions.begin("продолжи", demo=True)
    assert actions.begin("Отсортируй почту")["status"] == "ask"
    assert "action" not in actions.begin("по дате", demo=True)
    reply = actions.begin(CHAIN, screen={"bad": "screen"}, demo=True)
    assert reply["status"] == "done" and reply["demo"]["verified"]
    assert len(reply["steps"]) == 5 and "action" not in reply
    assert reply["steps"][:2] == ["Открыть браузер", "Открыть Outlook"]
    assert not actions.task
    calls = iter([False] * 14 + [True])
    result = actions.begin(CHAIN, demo=True, cancel=lambda: next(calls, True))
    assert result["status"] == "stopped" and "action" not in result
    assert actions.task is None


def test_simulated_postcondition_failure_and_invalid_proof(actions, monkeypatch):
    demo = MailDemo()
    demo.apply({"op": 9, "arg": "outlook", "label": ""}, "Открыть почту")
    with pytest.raises(ValueError):
        demo.apply(
            {
                "op": 2,
                "arg": "",
                "label": "Входящие",
                "point": [0.99, 0.99],
                "proof": "uia",
            },
            "Проверка",
        )
    monkeypatch.setattr(MailDemo, "check", lambda *_: False)
    result = actions.begin("отсортируй входящие по дате", demo=True)
    assert result["status"] == "unverified" and not result["demo"]["verified"]


def test_invalid_decoded_action_cannot_expand_scope(actions, monkeypatch):
    def wrong_plan(*_):
        return Decision(Goal.OPEN_BROWSER, (Step(Op.MAIL),), 0.99, "tokens")

    monkeypatch.setattr(actions.router, "plan", wrong_plan)
    result = actions.begin("открой браузер")
    assert result["status"] == "error" and "action" not in result


def test_partial_match_always_requires_choice(actions):
    demo = MailDemo()
    snap = demo.apply({"op": 9, "arg": "outlook", "label": ""}, "")
    reply = actions.begin("нажми «Поиск»", snap)
    assert reply["action"]["label"] == "Поиск в почте"
    snap["nodes"][2]["label"] = "Поиск по всем документам"
    reply = actions.begin("нажми «Поиск»", snap)
    assert reply["status"] == "choose" and "action" not in reply
    picked = actions.choose(0)
    assert (
        picked["status"] == "confirm"
        and picked["action"]["label"] == "Поиск по всем документам"
    )


def test_russian_action_regressions(actions):
    for query, kind, expected in CASES:
        assert evaluate(actions, query, kind) == expected, query


def test_existing_routing_challenge(actions):
    if actions.router.semantic is None:
        pytest.skip("Local semantic model is optional")
    lines = (ROOT / "bench/commands.tsv").read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, queries = line.split("\t")
        for q in queries.split("|"):
            state = State(
                scene=Scene.WINDOW, order=order_of(q), target=True, payload=True
            )
            assert actions.router.interpret(q, state).goal.name == expected, q
