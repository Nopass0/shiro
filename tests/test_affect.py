"""Replay tests for the public affect API. The shipped head needs only NumPy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from shira.affect import Affect, masked
from shira.events import AMBIENT, SPEECH, WARN
from shira.goals import Slots
from shira.plan_tokens import Goal
from shira.router import Intent, normalized

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
BASE = ROOT / ".local/models"
KEYS = {
    "style",
    "mood",
    "persona",
    "valence",
    "energy",
    "focus",
    "novelty",
    "rate",
    "length",
    "cue",
    "can_undo",
    "expression",
}


@pytest.fixture
def affect():
    return Affect(MODELS, clock=lambda: 0.0)


def event(code, source="mic", **values):
    return {
        "code": code,
        "source": source,
        "confidence": 0.95,
        "speech": 0.01,
        **values,
    }


def check(state):
    assert set(state) == KEYS
    assert state["style"] in {"neutral", "bright", "calm"}
    assert state["persona"] in {"auto", "serious", "playful"}
    assert state["cue"] in {"none", "ack", "chuckle", "hmm"}
    assert state["length"] in {"short", "normal", "long"}
    assert -1.0 <= state["valence"] <= 1.0
    assert 0.95 <= state["rate"] <= 1.05
    for field in ("energy", "focus", "novelty"):
        assert 0.0 <= state[field] <= 1.0
    ex = state["expression"]
    assert set(ex) == {
        "tone",
        "strength",
        "gesture_ms",
        "check_ms",
        "instruction",
        "delivery",
        "intent",
    }
    assert ex["delivery"] in {"neutral", "bright", "calm", "playful"}
    assert type(ex["gesture_ms"]) is int and 76 <= ex["gesture_ms"] <= 180
    assert type(ex["check_ms"]) is int and 16 <= ex["check_ms"] <= 90
    assert type(ex["tone"]) is float and -1.0 <= ex["tone"] <= 1.0
    assert type(ex["strength"]) is float and 0.0 <= ex["strength"] <= 1.0
    assert 0 < len(ex["instruction"]) < 90 and 0 < len(ex["intent"]) <= 32
    json.dumps(state, allow_nan=False)


def test_start_and_long_idle(affect):
    initial = affect.snapshot()
    assert initial == affect.tick() == affect.ingest()
    assert initial["style"] == "neutral"
    assert initial["mood"] == "ровно"
    assert initial["cue"] == "none"
    check(initial)
    state = affect.ingest("Ура, получилось!")
    assert state["energy"] > initial["energy"]
    for t in (0.1, 1, 16, 60, 120, 600, 3600):
        view = affect.tick(t)
        check(view)
        assert view["cue"] == "none"
        assert view["energy"] <= state["energy"]
        assert view["valence"] <= state["valence"]
        state = view
    assert state["mood"] == "спокойно"
    assert state["valence"] == 0
    assert affect.reset() == initial


def test_tick_cadence_and_out_of_order_clock(affect):
    other = Affect(MODELS)
    for actor in (affect, other):
        actor.ingest("Спасибо", sound=event(353), now=10.0)
    for t in np.linspace(10, 36, 1041):
        affect.tick(t)
    assert affect.tick(36.0) == other.tick(36.0) == affect.tick(28.5)
    assert affect.ingest(sound=event(354), now=42) == other.ingest(
        sound=event(354), now=42
    )
    with pytest.raises(ValueError):
        affect.tick(float("inf"))


@pytest.mark.parametrize(
    ("text", "style", "length", "cue"),
    [
        ("Привет", "bright", "short", "none"),
        ("Спасибо", "bright", "short", "ack"),
        ("Пошути", "bright", "normal", "chuckle"),
        ("Мне грустно", "calm", "short", "none"),
        ("Ты ошиблась", "calm", "short", "none"),
        ("Давай подумаем вместе", "neutral", "long", "hmm"),
        ("Что такое радуга", "neutral", "normal", "none"),
    ],
)
def test_turns(affect, text, style, length, cue):
    result = affect.ingest(text)
    check(result)
    assert (result["style"], result["length"], result["cue"]) == (style, length, cue)
    assert affect.tick()["cue"] == "none"


def test_context_is_continuous(affect):
    affect.ingest("Ура всё получилось")
    warm = affect.ingest("Что такое радуга", now=3)
    affect.reset()
    affect.ingest("Мне плохо")
    cautious = affect.ingest("Что такое радуга", now=3)
    assert warm["valence"] > cautious["valence"]
    assert warm["energy"] > cautious["energy"]
    assert warm["rate"] > cautious["rate"]
    assert cautious["style"] == "calm"


def test_outcomes_and_interruptions(affect):
    good = affect.ingest(outcome=True)
    affect.reset()
    bad = affect.ingest(outcome=False)
    assert good["valence"] > 0 > bad["valence"]
    assert bad["style"] == "calm" and bad["focus"] > good["focus"]
    for outcome in ("blocked", "cancelled", "failure", "pending", "success"):
        affect.reset()
        state = affect.ingest(outcome=outcome)
        assert state["cue"] == "none"
        check(state)
    affect.feedback("playful")
    stop = affect.ingest("Пошути", outcome="success", interrupted=True)
    assert (stop["style"], stop["length"], stop["cue"]) == ("calm", "short", "none")
    assert affect.ingest("Спасибо", now=1)["cue"] == "none"
    assert affect.ingest("Расскажи подробно", now=5)["length"] == "short"
    assert affect.ingest("Расскажи шутку", now=120)["cue"] == "chuckle"


@pytest.mark.parametrize(
    "text",
    [
        "Спасибо, но мне тревожно",
        "Мне не до шуток",
        "Не смешно",
        "Хватит",
        "Стой пожалуйста",
        "Авария на дороге",
        "Мама в больнице",
        "Помоги, пожар!",
        "Ха ха, мне больно",
        "Я в опасности",
        "Введи мой пароль",
        "Мне очень грустно",
    ],
)
def test_playfulness_cannot_override_caution(affect, text):
    affect.feedback("playful")
    response = affect.ingest(text)
    assert response["persona"] == "playful"
    assert response["style"] == "calm"
    assert response["cue"] == "none"
    assert response["rate"] <= 1


def test_quoted_slots_and_command_payloads(affect):
    first = "Напечатай «Ура всё получилось»"
    second = "Напечатай «мне грустно»"
    assert masked(first) == masked(second) == normalized(first)
    command = Intent(np.zeros(96), Goal.TYPE, Slots(content="Я расстроен"), 1)
    result = affect.ingest(first, command)
    assert result["cue"] == "none"
    assert result["focus"] > 0.75
    affect.reset()
    assert affect.ingest(second, command) == result
    affect.reset()
    assert affect.ingest("Напиши «расскажи шутку»")["cue"] == "none"


def test_cue_refractory_and_quiet(affect):
    assert affect.ingest("Расскажи шутку")["cue"] == "chuckle"
    for t in (0, 3, 20, 74.99):
        assert affect.ingest("Спасибо", now=t)["cue"] == "none"
    assert affect.ingest("Спасибо", now=75)["cue"] == "ack"
    assert affect.feedback("quieter", now=75)["cue"] == "none"
    assert affect.ingest("Спасибо", now=200)["cue"] == "none"
    affect.feedback("undo", now=200)
    assert affect.ingest("Спасибо", now=200)["cue"] == "ack"


def test_persona_is_session_only_and_independent_of_preferences(tmp_path):
    path = tmp_path / "local" / "settings.json"
    actor = Affect(MODELS, path=path, clock=lambda: 0.0)
    assert actor.feedback("playful")["style"] == "bright"
    assert not path.exists()
    serious = actor.feedback("serious")
    assert serious["style"] == "neutral" and serious["length"] == "short"
    assert not serious["can_undo"]
    assert actor.ingest("Спасибо")["cue"] == "none"
    actor.feedback("calmer")
    before = path.read_bytes()
    assert actor.feedback("playful")["style"] == "bright"
    assert actor.feedback("auto")["style"] == "calm"
    assert before == path.read_bytes()
    assert actor.feedback("serious")["can_undo"]
    assert actor.feedback("undo")["persona"] == "serious"
    assert not actor.tick()["can_undo"]
    assert actor.reset()["persona"] == "auto"
    other = Affect(MODELS, path=path)
    assert other.tick()["persona"] == "auto"


def test_feedback_is_bounded_and_exactly_reversible(affect):
    assert not affect.feedback("like")["can_undo"]
    affect.ingest("Спасибо")
    before = affect.snapshot()
    assert affect.feedback("dislike")["style"] == "neutral"
    assert affect.feedback("undo") == before
    assert affect.feedback("like")["can_undo"]
    assert affect.feedback("undo") == before
    for _ in range(20):
        affect.feedback("shorter")
        affect.feedback("longer")
    for _ in range(16):
        assert affect.snapshot()["can_undo"]
        affect.feedback("undo")
    assert not affect.tick()["can_undo"]
    assert affect.feedback("warmer")["style"] == "bright"
    assert affect.feedback("neutral")["style"] == "neutral"
    assert affect.feedback("reset") == before


def test_explicit_length_for_this_turn(affect):
    assert affect.feedback("shorter")["length"] == "short"
    assert affect.ingest("Объясни подробнее")["length"] == "long"
    assert affect.tick()["length"] == "short"
    assert affect.feedback("longer")["length"] == "long"
    assert affect.ingest("Кратко, который час")["length"] == "short"


def test_preferences_only_store_small_numeric_aggregates(tmp_path):
    path = tmp_path / "prefs.json"
    actor = Affect(MODELS, path=path, clock=lambda: 0.0)
    private = "Сиреневый фикус на балконе"
    actor.ingest(private)
    actor.ingest(sound=event(13, label=private, pcm=[3108, 5175]))
    assert not path.exists()
    actor.feedback("calmer")
    actor.feedback("longer")
    actor.feedback("like")
    body = json.loads(path.read_bytes())
    assert set(body) == {"version", "values"}
    assert len(body["values"]) == 6 and all(type(x) is int for x in body["values"])
    assert list(tmp_path.iterdir()) == [path]
    after = Affect(MODELS, path=path)
    assert after.tick()["style"] == "calm"
    assert after.tick()["length"] == "long"
    assert not after.tick()["can_undo"]
    after.feedback("reset")
    assert Affect(MODELS, path=path).tick()["style"] == "neutral"


def test_invalid_preference_and_failed_write_leave_previous_control(
    tmp_path, monkeypatch
):
    path = tmp_path / "prefs.json"
    path.write_text('{"version": 1, "values": [1, 99, 0, 0, 0, 0]}')
    actor = Affect(MODELS, path=path, clock=lambda: 0.0)
    assert actor.tick()["style"] == "neutral"
    actor.feedback("shorter")
    before = path.read_bytes()

    def reject(*_):
        raise PermissionError("simulated read-only drive")

    monkeypatch.setattr("shira.affect.os.replace", reject)
    with pytest.raises(PermissionError):
        actor.feedback("longer")
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]
    assert actor.tick()["length"] == "short"


def test_habituation_is_source_specific_and_recovers(affect):
    turns = [
        affect.ingest(sound=event(283 + i % 3, basis="custom"), now=i * 0.32)
        for i in range(30)
    ]
    scores = [t["novelty"] for t in turns]
    assert scores[0] > 0.90 and scores[-1] < 0.05
    assert all(t["cue"] == "none" for t in turns)
    assert affect.ingest(sound=event(283, "desktop"), now=10)["novelty"] > 0.50
    assert affect.ingest(sound=event(353), now=11)["novelty"] > 0.90
    assert affect.tick(90)["novelty"] == 0
    assert affect.ingest(sound=event(283), now=190)["novelty"] > 0.90


def test_warnings_never_trigger_audio_or_become_playful(affect):
    affect.feedback("playful")
    for i, code in enumerate(sorted(WARN) * 8):
        state = affect.ingest(sound=event(code), now=i * 0.32)
        assert (state["mood"], state["style"], state["cue"]) == (
            "настороженно",
            "calm",
            "none",
        )
    assert state["novelty"] < 0.10
    assert affect.ingest("Пошути", outcome="success", now=i * 0.32)["style"] == "calm"
    assert affect.tick(500)["style"] == "bright"
    assert affect.ingest(sound=event(317, confidence=0.4), now=501)["style"] == "calm"


def test_ignore_spurious_and_speech_windows(affect):
    base = affect.snapshot()
    for code in AMBIENT | SPEECH:
        assert affect.ingest(sound=event(code)) == base
    for anomaly in (
        None,
        {},
        event(-1),
        event(521),
        event(317, "other"),
        event(317, confidence=0.04),
        event(317, speech=0.92),
        event(317, silent=True),
        event(317, confidence=float("nan")),
        event(317, speech=float("inf")),
        event(317, confidence=2.0),
    ):
        assert affect.ingest(sound=anomaly) == base
    for code in range(521):
        state = affect.ingest(sound=event(code), now=code * 0.32)
        check(state)
        assert state["cue"] == "none"


def test_invalid_turns(affect):
    with pytest.raises(ValueError):
        affect.ingest("Проверка", vector=np.zeros(311))
    with pytest.raises(ValueError):
        affect.ingest("Проверка", vector=np.full(312, np.nan))
    with pytest.raises(ValueError):
        affect.ingest("а" * 4097)
    with pytest.raises(ValueError):
        affect.ingest(outcome="unknown")
    with pytest.raises(ValueError):
        affect.feedback("unknown")
    assert affect.tick() == affect.reset()


def test_optional_no_head(tmp_path):
    actor = Affect(tmp_path)
    assert actor.ingest("Спасибо")["cue"] == "none"
    assert actor.ingest("Стоп")["style"] == "calm"
    assert actor.ingest(sound=event(317))["mood"] == "настороженно"


@pytest.mark.skipif(
    not (BASE / "semantic.onnx").exists(), reason="optional local RuBERT"
)
def test_router_reuses_real_embedding(affect):
    from shira.router import Router
    from shira.semantic import Meaning

    router = Router(MODELS, Meaning(BASE, threads=1))
    for text in ("Спасибо", "Давай подумаем вместе", "Я вымотался", "Пошути"):
        intent = router.interpret(text)
        assert intent.goal == Goal.CHAT
        vec = intent.vector.copy()
        affect.reset()
        from_intent = affect.ingest(text, intent)
        affect.reset()
        assert affect.ingest(text, vector=vec) == from_intent
        np.testing.assert_array_equal(intent.vector, vec)


@pytest.mark.parametrize(
    "text",
    [
        "Широ, спасибо, но ничего не работает",
        "Как здорово, опять всё сломалось",
        "Ага, спасибо, ты мне не помогла",
        "Терпеть не могу твои шутки",
        "Широ, стой",
    ],
)
def test_mixed_requests_do_not_get_a_cheerful_cue(affect, text):
    affect.feedback("playful")
    result = affect.ingest(text)
    assert result["style"] == "calm"
    assert result["cue"] == "none"


def test_new_name_and_positive_recovery(affect):
    assert affect.ingest("Широ, спасибо")["cue"] == "ack"
    affect.reset()
    assert affect.ingest("Ничего не сломалось мы молодцы")["style"] == "bright"


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("Широ, ты умница", "смущённо"),
        ("Подбодри меня", "ободряюще"),
        ("Я проиграл", "ободряюще"),
        ("Почему так долго", "терпеливо"),
        ("Мы победили", "ликуя"),
        ("Давай поиграем", "с азартом"),
    ],
)
def test_learned_expression_is_not_just_the_legacy_style(affect, text, intent):
    state = affect.ingest(text)
    check(state)
    assert state["expression"]["intent"] == intent
    assert affect.snapshot()["expression"] == state["expression"]


def test_repeated_call_habituation_and_reset(affect):
    first = affect.ingest("Широ", now=1)["expression"]
    second = affect.ingest("Широ", now=4)["expression"]
    assert first["intent"] == "внимательно" and second["intent"] == "с готовностью"
    assert second["strength"] > first["strength"]
    assert second["instruction"] != first["instruction"]
    assert affect.ingest("Широ", now=40)["expression"]["intent"] == first["intent"]
    affect.reset()
    assert affect.ingest("Широ", now=1)["expression"] == first


def test_task_timing_failure_recovery_and_game_context(affect):
    start = affect.ingest("Собери пазл", activity="puzzle", now=1)
    assert start["expression"]["intent"] == "с любопытством"
    assert (
        affect.ingest(outcome="pending", now=2)["expression"]["intent"]
        == "с любопытством"
    )
    assert affect.tick(8)["expression"]["intent"] == "терпеливо"
    failure = affect.ingest(outcome=False, now=10)
    assert failure["expression"]["intent"] == "осторожно"
    retry = affect.ingest("Ещё раз", activity="puzzle", now=11)
    win = affect.ingest(outcome=True, now=12)
    for state in (start, failure, retry, win):
        check(state)
        assert state["cue"] == "none"
    for name in ("gesture_ms", "check_ms"):
        assert (
            failure["expression"][name]
            > retry["expression"][name]
            > start["expression"][name]
        )
    assert win["expression"]["intent"] == "ликуя"
    assert win["expression"]["strength"] > start["expression"]["strength"]
    assert (
        win["expression"]["tone"]
        > start["expression"]["tone"]
        > failure["expression"]["tone"]
    )
    assert win["valence"] > 0.5 and win["rate"] > failure["rate"]
    affect.reset()
    quick = affect.ingest(outcome=True, activity="task", elapsed_ms=120)
    affect.reset()
    slow = affect.ingest(outcome=True, activity="task", elapsed_ms=6800)
    assert quick["expression"]["intent"] == "довольно"
    assert slow["expression"]["intent"] == "с облегчением"
    assert (
        win["expression"]["tone"]
        > slow["expression"]["tone"]
        > quick["expression"]["tone"]
    )


def test_slow_action_and_expired_pending(affect):
    state = affect.ingest(outcome="pending", activity="game", elapsed_ms=8100)
    assert state["expression"]["intent"] == "терпеливо"
    assert state["expression"]["delivery"] == "calm"
    assert affect.tick(200)["expression"]["intent"] == "ровно"
    assert affect.ingest(outcome=True, now=201)["expression"]["intent"] == "довольно"
    affect.reset()
    assert (
        affect.ingest("Начинаем", activity="task", elapsed_ms=7580)["expression"][
            "intent"
        ]
        == "терпеливо"
    )


def test_game_inferred_from_intent_and_optional_text(affect):
    intent = Intent(np.zeros(96), Goal.CHESS, Slots(), 1)
    for args in (("Начни партию", intent), ("Давай поиграем",)):
        affect.reset()
        before = affect.ingest(*args)
        assert before["expression"]["intent"] == "с азартом"
        assert before["cue"] == "none"
        assert affect.ingest(outcome="success")["expression"]["intent"] == "ликуя"
        assert affect.ingest(outcome="success")["expression"]["intent"] == "довольно"


def test_playful_serious_and_guarded_expression(affect):
    serious = affect.feedback("serious")["expression"]
    playful = affect.feedback("playful")["expression"]
    assert serious["delivery"] == "neutral" and playful["delivery"] == "playful"
    assert serious["strength"] < playful["strength"]
    assert serious["tone"] < playful["tone"]
    assert serious["gesture_ms"] > playful["gesture_ms"]
    praise = affect.ingest("Широ, ты лучшая")
    assert praise["expression"]["intent"] == "смущённо"
    assert praise["expression"]["delivery"] == "playful"
    for state in (
        affect.ingest("Помоги, пожар", now=1),
        affect.ingest(outcome="success", activity="game", now=2),
        affect.ingest("Пошути", now=3),
        affect.ingest(interrupted=True, now=15),
        affect.feedback("playful", now=16),
        affect.ingest(outcome="blocked", now=29),
    ):
        ex = state["expression"]
        assert ex["delivery"] == "calm" and ex["tone"] < 0
        assert ex["intent"] not in ("ликуя", "озорно", "с азартом")
        assert state["cue"] == "none"
        assert state["persona"] == "playful"
    assert affect.snapshot(400)["expression"]["delivery"] == "playful"
    assert affect.reset()["expression"]["delivery"] == "neutral"


def test_expression_context_declines_spurious_clicks_and_signals(affect):
    click = affect.ingest(sound=event(485))
    assert click["expression"]["intent"] == "прислушиваясь"
    for i in range(22):
        state = affect.ingest(sound=event(485 + i % 2), now=i * 0.4)
        assert state["cue"] == "none"
    assert state["expression"]["intent"] == "ровно"
    signal = affect.ingest(sound=event(476, "desktop"), now=10)
    assert signal["expression"]["intent"] == "насторожившись"
    assert signal["cue"] == "none"
    warning = affect.ingest(sound=event(317), now=11)
    assert warning["expression"]["intent"] == "настороженно"
    assert (
        affect.ingest(sound=event(485, "desktop"), now=12)["expression"]["delivery"]
        == "calm"
    )


@pytest.mark.parametrize("elapsed", [True, -0.1, float("nan"), float("inf"), "10", [5]])
def test_invalid_observations_do_not_mutate_state(affect, elapsed):
    before = affect.snapshot()
    with pytest.raises(ValueError):
        affect.ingest("Широ", activity="task", elapsed_ms=elapsed)
    with pytest.raises(ValueError):
        affect.ingest("Широ", activity="user-selected text")
    assert affect.snapshot() == before


def test_style_instructions_are_closed_and_session_only(affect):
    from shira.affect import DELIVERY, PLAYFUL

    private = "перенеси фиолетовый груз в четвёртый квадрат"
    allowed = {v[3] for v in DELIVERY.values()} | set(PLAYFUL.values())
    state = affect.ingest(f"Расскажи про «{private}»")
    assert state["expression"]["instruction"] in allowed
    assert private not in repr(vars(affect._expression))
    assert private not in json.dumps(state, ensure_ascii=False)
    actor = affect.feedback("quieter")
    assert actor["expression"]["strength"] < state["expression"]["strength"]
    assert affect.feedback("undo")["expression"] == state["expression"]


def test_previous_checkpoint_without_nuance_still_works(tmp_path):
    with np.load(MODELS / "affect.npz", allow_pickle=False) as archive:
        old = {
            key: archive[key] for key in archive.files if not key.startswith("nuance_")
        }
    np.savez(tmp_path / "affect.npz", **old)
    actor = Affect(tmp_path)
    assert actor.model.nuance is None
    assert actor.ingest("Спасибо")["expression"]["intent"] == "тепло"
    assert (
        actor.ingest(activity="game", outcome=True)["expression"]["intent"] == "ликуя"
    )


def test_spoken_style_changes_are_not_scored_twice(monkeypatch):
    """Control phrases must not be reinterpreted as signs of frustration."""
    from shira.vocal import STYLES
    from shira.worker import Local

    monkeypatch.chdir(ROOT)
    out = []
    worker = Local(BASE, MODELS, MODELS, None, out.append)
    try:
        expected = {
            "warmer": "bright",
            "calmer": "calm",
            "serious": "neutral",
            "playful": "bright",
        }
        for i, (text, preference) in enumerate(STYLES.items()):
            worker.affect.feedback("reset")
            worker.affect.reset()
            out.clear()
            worker.command({"cmd": "ask", "id": i, "text": "Широ, " + text})
            response = out[-1]
            assert response["route"] == "voice"
            state = response["mood"]
            assert state["cue"] == "none"
            if preference in expected:
                assert state["style"] == expected[preference]
            if preference in ("auto", "playful", "serious"):
                assert state["persona"] == preference
        worker.command({"cmd": "inputs", "mic": True, "system": False})
        worker.command(
            {"cmd": "ambient", "sound": event(317, label="сирена", alarm=True)}
        )
        worker.command({"cmd": "feedback", "value": "playful"})
        assert out[-1]["mood"]["style"] == "calm"
    finally:
        worker.close()


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("Широ, ты тупая!", "с лёгкой обидой"),
        ("Ты меня бесишь", "с лёгкой обидой"),
        ("Ты просто дура", "с лёгкой обидой"),
        ("Широ, опять не получилось", "с досадой"),
        ("Снова та же ошибка!", "с досадой"),
        ("Сколько можно повторять?", "с досадой"),
    ],
)
def test_direct_harshness_and_frustration_are_brief(affect, text, intent):
    affect.feedback("playful")
    view = affect.ingest(text)
    check(view)
    ex = view["expression"]
    assert ex["intent"] == intent
    assert ex["tone"] < 0 and ex["delivery"] == view["style"] == "calm"
    assert view["cue"] == "none"
    assert affect.snapshot(1)["expression"]["intent"] == intent
    assert affect.snapshot(90)["expression"]["delivery"] == "playful"


@pytest.mark.parametrize(
    "text",
    [
        "Ты не дура",
        "Она сказала, что ты тупая",
        "Объясни фразу «ты меня бесишь»",
        "Переведи «снова та же ошибка»",
        "Ты такая умница",
        "Мне сейчас обидно",
        "Я в опасности, ты меня бесишь",
        "Опять не сработало, мне страшно",
    ],
)
def test_negative_delivery_does_not_generalize_to_distress_or_quotes(affect, text):
    state = affect.ingest(text)
    assert state["expression"]["intent"] not in {"с досадой", "с лёгкой обидой"}
    affect.reset()
    command = Intent(np.zeros(96), Goal.TYPE, Slots(content="Ты меня бесишь"), 1)
    assert (
        affect.ingest("Ты меня бесишь", command)["expression"]["intent"] == "собранно"
    )


def test_frustration_depends_on_repeated_failure_and_resets_on_success(affect):
    assert affect.ingest(outcome=False)["expression"]["intent"] == "осторожно"
    second = affect.ingest(outcome=False, now=3)
    assert second["expression"]["intent"] == "с досадой"
    assert second["expression"]["delivery"] == "calm"
    assert (
        affect.ingest(outcome="success", now=4)["expression"]["intent"]
        == "с облегчением"
    )
    assert affect.ingest(outcome=False, now=7)["expression"]["intent"] == "осторожно"
    assert affect.ingest(outcome=False, now=60)["expression"]["intent"] == "осторожно"
    assert (
        affect.ingest(outcome="blocked", now=61)["expression"]["intent"]
        == "осмотрительно"
    )
    assert affect.ingest(outcome=False, now=62)["expression"]["intent"] == "осторожно"


def test_recovery_does_not_override_distress_or_alarm(affect):
    affect.ingest(outcome=False)
    state = affect.ingest("Мне страшно", outcome="success", now=2)
    assert state["expression"]["intent"] == "бережно"
    assert state["style"] == "calm"
    warning = affect.ingest("Помоги, пожар", outcome=True, now=3)
    assert warning["expression"]["intent"] == "настороженно"
