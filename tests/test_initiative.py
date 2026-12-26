"""Deterministic synthetic streams, no user data, devices or network."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from shira import initiative
from shira.affect import Affect
from shira.initiative import ACTIVITIES, Initiative

MODELS = Path(__file__).resolve().parents[1] / "models"
STATUS = {"enabled", "learned", "last", "selected", "can_undo", "paused"}


@pytest.fixture
def actor():
    return Initiative(MODELS, clock=lambda: 0.0)


@pytest.fixture
def affect():
    return Affect(MODELS, clock=lambda: 0.0)


@pytest.fixture
def mood(affect):
    return affect.snapshot()


def check(idea, kind="suggestion"):
    assert set(idea) == {"activity", "kind", "reason", "text"}
    assert idea["kind"] == kind
    assert idea["reason"] and idea["reason"] in idea["text"]
    assert 12 <= len(idea["text"]) <= 150
    if kind == "suggestion":
        assert idea["activity"] in ACTIVITIES
    else:
        assert idea["activity"] is None
    assert json.loads(json.dumps(idea)) == idea


def test_default_off_explicit_opinion_and_stop(actor, mood):
    assert actor.state() == {
        "enabled": False,
        "learned": False,
        "last": None,
        "selected": None,
        "can_undo": False,
        "paused": False,
    }
    assert actor.tick(mood, idle_s=40000) is None
    idea = actor.opinion(mood)
    check(idea)
    assert actor.state()["selected"] is None
    actor.enable(True)
    assert actor.tick(mood, idle_s=40000, now=121) is None
    idea = actor.tick(mood, idle_s=40000, now=900)
    check(idea)
    assert actor.state()["selected"] == idea["activity"]
    stopped = actor.stop()
    assert set(stopped) == STATUS
    assert stopped["last"] is stopped["selected"] is None and not stopped["enabled"]
    assert not actor.feedback("like")["learned"]
    actor.observe("Хорошо")
    assert actor.tick(mood, idle_s=40000, now=5000) is None
    actor.enable(True)
    assert actor.tick(mood, idle_s=40000, now=5119.99) is None
    check(actor.tick(mood, idle_s=40000, now=5120))


def test_one_offer_per_silence_no_feedback_loop(actor, mood):
    actor.enable(True, now=10)
    assert actor.tick(mood, idle_s=1200, now=129) is None
    assert actor.tick(mood, idle_s=119, now=130) is None
    idea = actor.tick(mood, idle_s=120, now=130)
    check(idea)
    assert actor.state()["last"] == idea
    for t in (131, 400, 430, 11300, 2e6):
        assert actor.tick(mood, idle_s=t, now=t) is None
    assert actor.state()["selected"] is None
    assert not actor.feedback("dislike")["learned"]
    actor.observe(activity="reflex", outcome=True)
    assert actor.tick(mood, idle_s=600, now=2e6 + 600) is None
    actor.observe("Снова привет", now=2e6 + 601)
    check(actor.tick(mood, idle_s=120, now=2e6 + 721))


def test_spacing_and_user_deferral(actor, mood):
    actor.enable(True)
    check(actor.tick(mood, idle_s=120, now=120))
    actor.observe("Спасибо", now=132)
    assert actor.tick(mood, idle_s=887, now=1019) is None
    check(actor.tick(mood, idle_s=888, now=1020))
    assert actor.feedback("later")["paused"]
    assert not actor.state()["learned"]
    actor.observe("Привет", now=1100)
    assert actor.tick(mood, idle_s=1719, now=2819.9) is None
    check(actor.tick(mood, idle_s=1720, now=2820))
    assert not actor.state()["paused"]
    actor.observe("Широ, не сейчас", now=2830)
    assert actor.tick(mood, idle_s=8000, now=10830) is None
    assert not actor.state()["paused"]


@pytest.mark.parametrize(
    "phrase",
    ["Стоп!", "Широ, не мешай", "Не беспокой меня", "Выключи инициативу", "Хватит"],
)
def test_direct_stop_with_quoted_false_positive(actor, mood, phrase):
    actor.enable(True)
    assert actor.observe(f"Напечатай «{phrase}»")["enabled"]
    assert not actor.observe(phrase)["enabled"]
    assert actor.tick(mood, idle_s=8000, now=8000) is None


def test_busy_recent_warning_and_interruptions(actor, affect, mood):
    actor.enable(True)
    assert actor.tick(mood, idle_s=1000, busy=True, now=120) is None
    assert actor.tick(mood, idle_s=1119, now=239.99) is None
    for t, view in [
        (240, affect.ingest("Помоги, пожар!", now=240)),
        (370, affect.ingest(interrupted=True, now=370)),
        (500, affect.ingest("Мне страшно", now=500)),
        (630, affect.ingest("Ты меня бесишь", now=630)),
        (
            760,
            affect.ingest(
                sound={
                    "code": 485,
                    "source": "mic",
                    "confidence": 0.97,
                    "speech": 0.01,
                },
                now=760,
            ),
        ),
    ]:
        assert actor.tick(view, idle_s=2000, now=t) is None
    assert actor.tick(affect.tick(879.9), idle_s=2000, now=879.9) is None
    check(actor.tick(affect.tick(880), idle_s=2000, now=880))


@pytest.mark.parametrize(
    "update",
    [
        {"energy": float("nan")},
        {"focus": 5},
        {"valence": "0.3"},
        {"novelty": 0.6},
        {"mood": "unknown"},
        {"persona": "guest"},
        {"expression": {}},
        {"expression": {"intent": "arbitrary"}},
    ],
)
def test_invalid_mood_never_yields_an_activity(actor, mood, update):
    actor.enable(True)
    assert actor.tick({**mood, **update}, idle_s=600, now=600) is None
    assert actor.tick(None, idle_s=900, now=900) is None
    check(actor.opinion({**mood, **update}), "pause")


def test_unfinished_is_explicit_local_and_one_shot(actor, mood):
    actor.enable(True)
    actor.observe("Оставим задачу на потом", unfinished=True)
    reminder = actor.tick(mood, idle_s=120, now=120)
    check(reminder, "reminder")
    assert actor.state()["selected"] is None
    actor.observe("Хорошо", now=130)
    check(actor.tick(mood, idle_s=900, now=1030))
    actor.reset()
    actor.enable(True)
    actor.observe("Незавершённая задача", unfinished=True)
    actor.observe(outcome=True)
    check(actor.tick(mood, idle_s=120, now=120))
    actor.reset()
    actor.enable(True)
    actor.observe("Незавершённая задача", unfinished=True)
    check(actor.tick(mood, idle_s=2200, now=2200))


@pytest.mark.parametrize("outcome", ["pending", "blocked", "cancelled"])
def test_pending_blocked_or_cancelled_task_is_not_an_invitation(actor, mood, outcome):
    actor.enable(True)
    actor.observe("Новая задача", outcome=outcome, unfinished=True)
    assert actor.tick(mood, idle_s=2000, now=2000) is None
    if outcome == "pending":
        check(actor.opinion(mood), "pause")
        actor.observe("Проверено", outcome=True)
        check(actor.tick(mood, idle_s=950, now=2950))


def test_failure_pause_and_recovery(actor, mood):
    actor.enable(True)
    actor.observe(activity="chess", outcome=False, now=10)
    actor.observe(activity="chess", outcome="failure", now=40)
    check(actor.tick(mood, idle_s=120, now=160), "pause")
    assert actor.tick(mood, idle_s=1000, now=1160) is None
    actor.observe("Победа", activity="chess", outcome=True)
    check(actor.opinion(mood))


@pytest.mark.parametrize(
    ("energy", "focus", "activity"),
    [
        (0.44, 0.89, "chess"),
        (0.86, 0.46, "reflex"),
        (0.55, 0.62, "arc"),
        (0.28, 0.19, "mosaic"),
    ],
)
def test_context_and_style_select_only_supported_activities(
    actor, mood, energy, focus, activity
):
    idea = actor.opinion({**mood, "energy": energy, "focus": focus})
    check(idea)
    assert idea["activity"] == activity
    actor.reset()
    assert actor.opinion({**mood, "persona": "playful"})["activity"] == "reflex"
    actor.reset()
    assert actor.opinion({**mood, "persona": "serious"})["activity"] == "arc"


def test_learning_one_vote_per_idea_exact_undo_across_outcomes(tmp_path, mood):
    path = tmp_path / "settings" / "initiative.json"
    actor = Initiative(MODELS, path=path, clock=lambda: 0)
    actor.enable(True)
    assert not actor.feedback("like")["learned"]
    idea = actor.opinion(mood)
    name = idea["activity"]
    actor.observe(activity=name, outcome="success")
    baseline = path.read_bytes()
    assert not actor.state()["can_undo"]
    assert actor.feedback("like")["can_undo"]
    once = path.read_bytes()
    actor.feedback("dislike")
    assert path.read_bytes() == once
    assert actor.opinion(mood)["activity"] == name
    assert "нравилась" in actor.state()["last"]["reason"]
    actor.feedback("undo")
    assert path.read_bytes() == baseline
    actor.opinion(mood)
    actor.feedback("like")
    actor.observe(activity=name, outcome=False)
    actor.feedback("undo")
    counts = json.loads(path.read_text())["values"]
    offset = 4 * ACTIVITIES.index(name)
    assert counts[offset : offset + 4] == [0, 0, 1, 1]
    assert sum(counts) == 2
    actor.reset()
    assert actor.state()["learned"] and not actor.state()["enabled"]
    restored = Initiative(MODELS, path=path)
    assert restored.state()["learned"] and not restored.state()["can_undo"]
    restored.feedback("reset")
    assert not Initiative(MODELS, path=path).state()["learned"]


def test_dislikes_omit_activities_and_all_dislikes_stay_quiet(actor, mood):
    actor.enable(True)
    seen = set()
    for _ in range(4):
        idea = actor.opinion(mood)
        check(idea)
        assert idea["activity"] not in seen
        seen.add(idea["activity"])
        actor.feedback("dislike")
    assert seen == set(ACTIVITIES)
    check(actor.opinion(mood), "pause")
    actor.observe("Привет")
    assert actor.tick(mood, idle_s=2000, now=2000) is None
    actor.feedback("undo")
    check(actor.opinion(mood))


def test_private_inputs_and_untrusted_labels_never_survive(tmp_path, mood):
    path = tmp_path / "initiative.json"
    actor = Initiative(MODELS, path=path, clock=lambda: 0)
    marker = "перенеси фиолетовый груз в четвёртый квадрат"
    actor.observe(marker, activity="arc", outcome=True)
    assert not actor.state()["learned"] and not path.exists()
    actor.enable(True)
    actor.observe(marker, activity=marker, outcome=True)
    assert not path.exists()
    actor.observe("мой пароль " + marker, activity="arc", outcome=True)
    assert not path.exists()
    assert actor.tick(mood, idle_s=3600, now=3600) is None
    actor.observe(marker, activity="chess", outcome=True, unfinished=True)
    assert marker not in repr(vars(actor))
    card = actor.opinion(mood)
    card["activity"] = marker
    actor.state()["last"]["text"] = marker
    assert marker not in repr(vars(actor))
    assert marker not in json.dumps(actor.state(), ensure_ascii=False)
    data = json.loads(path.read_text())
    assert set(data) == {"version", "values"}
    assert data["version"] == 1 and len(data["values"]) == 16
    assert all(type(i) is int and 0 <= i <= 32 for i in data["values"])
    assert len(path.read_bytes()) < 150 and marker not in path.read_text()
    assert list(tmp_path.iterdir()) == [path]


def test_long_run_bounds_reversibility_and_failures_have_lower_priority(actor, mood):
    actor.enable(True)
    base = dict(mood, energy=0.55, focus=0.62)
    assert actor.opinion(base)["activity"] == "arc"
    actor.reset()
    actor.enable(True)
    actor.observe(activity="arc", outcome=False)
    actor.observe(activity="arc", outcome=False, now=10)
    assert actor.opinion(base, now=600)["activity"] != "arc"
    actor.feedback("reset")
    actor.reset()
    actor.enable(True)
    for i in range(180):
        actor.opinion(base, now=4000 * i)
        prev = actor._counts
        actor.feedback("like")
        assert len(actor._history) <= 16
        assert all(sum(actor._counts[j : j + 2]) <= 32 for j in range(0, 16, 2))
        if i % 17 == 16:
            actor.feedback("undo")
            assert actor._counts == prev


@pytest.mark.parametrize(
    "payload",
    [
        b"{",
        b"{}",
        json.dumps({"version": 1, "values": [False] * 16}).encode(),
        json.dumps({"version": 1, "values": [32] * 16}).encode(),
        json.dumps({"version": 1, "values": [0] * 15 + [1]}).encode() + b" " * 600,
        json.dumps({"version": True, "values": [0] * 15 + [1]}).encode(),
    ],
)
def test_invalid_storage_does_not_affect_new_choices(tmp_path, payload):
    path = tmp_path / "state.json"
    path.write_bytes(payload)
    assert not Initiative(MODELS, path=path).state()["learned"]
    assert path.read_bytes() == payload


def test_no_learning_or_undo_on_failed_persistence(actor, mood, monkeypatch):
    def broken(*args):
        raise OSError

    actor.enable(True)
    actor.opinion(mood)
    before = actor.state()
    monkeypatch.setattr(initiative, "save_preferences", broken)
    with pytest.raises(OSError):
        actor.feedback("like")
    assert actor.state() == before


def test_f9_does_not_wait_for_profile_io_or_revive_an_offer(actor, mood, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def slow(*args):
        entered.set()
        assert release.wait(5)

    actor.enable(True)
    actor.opinion(mood)
    monkeypatch.setattr(initiative, "save_preferences", slow)
    learner = threading.Thread(target=actor.feedback, args=("like",))
    learner.start()
    try:
        assert entered.wait(2)
        assert actor.stop()["last"] is None
        assert not release.is_set()
    finally:
        release.set()
        learner.join(5)
    assert not learner.is_alive()
    assert actor.state()["learned"]
    assert actor.state()["last"] is actor.state()["selected"] is None
    assert actor.tick(mood, idle_s=10000, now=10000) is None


def test_invalid_values_cannot_change_state(actor, mood):
    before = actor.state()
    for fn in (
        lambda: actor.enable(1),
        lambda: actor.feedback("other"),
        lambda: actor.observe(outcome="published"),
        lambda: actor.observe(text="x" * 4097),
        lambda: actor.observe(unfinished=0),
        lambda: actor.observe(now=float("nan")),
        lambda: actor.tick(mood, idle_s=-0.01),
        lambda: actor.tick(mood, idle_s=float("inf")),
        lambda: actor.tick(mood, idle_s=True),
        lambda: actor.tick(mood, idle_s=10, busy=0),
    ):
        with pytest.raises(ValueError):
            fn()
        assert actor.state() == before
