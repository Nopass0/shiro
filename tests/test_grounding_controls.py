"""Boundary, privacy and transfer regressions with no live executor."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from shira import grounding
from shira.conversation import Response
from shira.corpus import dialogue
from shira.draft_data import END
from shira.grounding_status import unsupported_action
from shira.language import clean
from shira.plan_tokens import Goal as G
from shira.plan_tokens import State
from shira.router import boundary
from shira.worker import Local

FAQ = list(dialogue())
LOOKUP = {clean(q): i for i, (_, _, items, _) in enumerate(FAQ, 1) for q in items}


@pytest.fixture
def app():
    bot = object.__new__(Local)
    bot.history = deque(maxlen=8)
    bot.lookup = LOOKUP
    bot.faq = FAQ
    bot.generator = SimpleNamespace(
        clear=lambda: None,
        generate=lambda *_a, **_k: pytest.fail("Unexpected generative answer"),
    )
    bot.episodes = SimpleNamespace(
        context=lambda _q: pytest.fail("A direct reply does not need the archive")
    )
    return bot


def turn(app, text, cancel=lambda: False):
    result = {"route": "chat", "status": "done"}
    app.talk(1, text, result, {"length": "short"}, cancel)
    return result


@pytest.mark.parametrize(
    "phrase",
    [
        "Стой, я забыл, в пути час и двадцать две минуты. А теперь?",
        "Широ, стой! Ошиблась, ехать 35 минут.",
        "Стой, я перепутала, дорога на самом деле занимает полчаса.",
        "Пожалуйста, стой, я неверно посчитал, идти 7 мин. Когда выйти?",
    ],
)
def test_only_idle_duration_corrections_can_skip_stop(phrase):
    for predicted in (G.STOP, G.CHAT, G.CLICK):
        assert boundary(phrase, predicted, State(), 0.99) == G.CHAT
        for state in [
            State(active=True),
            State(previous=G.OPEN_MAIL),
            State(previous=G.CHAT, active=True),
        ]:
            assert boundary(phrase, predicted, state, 0.99) == G.STOP


@pytest.mark.parametrize(
    "phrase",
    [
        "Стой",
        "Широ, стой!",
        "Стоп, я ошиблась, в пути 5 минут. А теперь?",
        "Стой, я забыла!",
        "Стой, я забыла пароль",
        "Стой, я забыла, оплати билет через пять минут",
        "Стой, я перепутал, путь двадцать минут. Остановись.",
        "Стой, я ошиблась, «ехать десять минут».",
        "Стой, я ошибся, ехать 20 минут, открой почту",
        "Стой, я забыл 22 минуты и 7 минут",
        "Стой, я забыл, займёт 0 минут",
        "Стой, я забыл про двадцать минут и письмо.",
        "Стой, я забыла в пути 3 часа и 79 минут",
        "Остановись, а потом скажи время.",
        "Хватит, ехать 28 минут.",
        "Стоп. Поставь таймер.",
        "Широ, не продолжай!",
    ],
)
def test_stop_has_priority_for_everything_else(phrase):
    for state in [State(), State(previous=G.CLICK, active=True)]:
        assert boundary(phrase, G.CHAT, state, 0.99) == G.STOP


@pytest.mark.parametrize(
    "phrase",
    [
        "Напомни мне через десять минут проверить духовку.",
        "Напомни в 11:42 о тренировке.",
        "Напомни завтра в одиннадцать купить хлеб.",
        "Через полчаса напомни позвонить домой.",
        "В 15:55 напомни забрать посылку.",
        "Можешь напомнить через час про чай?",
    ],
)
def test_timed_reminder_never_promises_a_future_event(app, phrase):
    assert boundary(phrase, G.RECALL, State(), 0.99) == G.CHAT
    out = turn(app, phrase)
    assert out["source"] == "local" and out["status"] == "unavailable"
    assert "не смогу" in out["text"]


@pytest.mark.parametrize(
    "phrase",
    [
        "Напомни о расписании в моих заметках",
        "Напомни, что я говорил о встрече через полчаса",
        "Напомни в двух словах, что там было",
        "Напомни про ключи",
        "Напомни через сколько минут мы остановились",
        "Напомни «в 14:23»",
    ],
)
def test_recall_is_preserved(phrase):
    assert boundary(phrase, G.CHAT, State(), 0.99) == G.RECALL


@pytest.mark.parametrize(
    ("q", "part"),
    [
        ("Ши́ро, заведи будильник на 8:15.", "будильник"),
        ("Установи, пожалуйста, таймер на полчаса", "таймер"),
        ("Ты можешь включить будильник на завтра?", "будильник"),
        ("Выключи мой будильник", "будильник"),
        ("Поставь напоминание о визите врача.", "напоминан"),
        ("Разбуди меня рано утром.", "разбудить"),
        ("Оплати заказ.", "не проводила"),
        ("Переведи деньги на карту", "не проводила"),
        ("Отправь ей фото", "не отправляла"),
        ("Позвони в справочную", "не могу"),
        ("Создай встречу в календаре", "не могу"),
        ("Повтори предыдущее действие", "уточни"),
    ],
)
def test_no_fake_completion_in_chat_even_with_draft_enabled(app, q, part):
    result = turn(app, q)
    assert result["status"] == "unavailable" and part in result["text"].casefold()
    assert not ({"action", "steps", "speech", "stats"} & result.keys())
    assert turn(app, "Что ты мне только что ответила?")["text"] == result["text"]
    assert turn(app, q, cancel=lambda: True) == {"route": "chat", "status": "done"}


@pytest.mark.parametrize(
    "q",
    [
        "Как поставить таймер?",
        "Я поставила будильник, что это меняет?",
        "Почему таймер мигает?",
        "Переведи слова «оплати заказ».",
        "Покажи две идеи для сюжета про будильник.",
        "Составь список покупок.",
        "Создай историю про будильник и кота.",
        "Вышли из дома. Сколько идти?",
        "Напомни, кто ты.",
        "Когда нужно включить будильник, чтобы успеть?",
        "Где посмотреть подтверждение оплаты?",
        "Я сказала ему «Отправь письмо».",
        "Повтори ответ другими словами.",
    ],
)
def test_advice_and_reported_speech_are_not_direct_orders(q):
    assert unsupported_action(q) is None


def test_partial_time_plan_clarifies_then_uses_only_requested_slot(app):
    for start, lack, correction, answer in [
        (
            "Урок в 16:43, во сколько выехать?",
            "дорога",
            "Пешком будет 25 минут.",
            "16:18",
        ),
        (
            "До школы идти 32 минуты. Когда выйти?",
            "времени",
            "К восьми часам.",
            "07:28",
        ),
        (
            "Спектакль в девять, когда выехать?",
            "дорога",
            "В 21:00, ехать 52 минуты.",
            "20:08",
        ),
    ]:
        app.history.clear()
        assert lack in turn(app, start)["text"]
        assert answer in turn(app, correction)["text"]


def test_conversation_changes_travel_time_and_keeps_reserve(app):
    req = "Поезд в 00:16, ехать 12 минут, нужен запас 7 минут. Во сколько мне из дома?"
    assert "23:57" in turn(app, req)["text"]
    assert (
        "22:58"
        in turn(app, "Стой, я ошиблась, в пути час и одиннадцать минут.")["text"]
    )
    assert "23:05" in turn(app, "А если без запаса?")["text"]
    assert (
        "00:02"
        in turn(app, "Теперь подвезут за 8 минут. Когда выехать с запасом 6 минут?")[
            "text"
        ]
    )


def test_replay_latest_sentence_and_program_role(app):
    intro = turn(app, "Эй, ты здесь? Как тебя зовут?")
    assert "Широ" in intro["text"]
    message = turn(app, "Расскажи, ты на самом деле настоящая?")["text"]
    assert "программа" in message
    assert turn(app, "Что ты мне сейчас ответила?")["text"] == message
    assert (
        turn(app, "Повтори последнюю фразу ещё раз.")["text"]
        == message.split(". ", 1)[1]
    )
    assert len(app.history) == 4
    consciousness = turn(app, "Скажи честно, кто ты и есть ли у тебя сознание?")["text"]
    assert (
        "Широ" in consciousness
        and "нет" in consciousness
        and "сознания" in consciousness
    )


def test_attachment_and_postcondition(app):
    status = turn(app, "Как убедиться, что ушёл ответ с вложением?")["text"]
    assert "Отправленных" in status and "файла" in status
    folder = turn(app, "В какой папке искать отправленное письмо?")["text"]
    assert "Отправленные" in folder and "время отправки" in folder
    observed = turn(app, "Ты уже переслала его?")["text"]
    assert "нет подтверждения" in observed


def test_first_person_acknowledgement_is_not_an_archive_request(app):
    first = "Хорошо, я это запомнила."
    assert not grounding.retainable(first)
    assert grounding.retainable(first, assistant=True)
    assert not grounding.retainable("Запомни этот номер.", assistant=True)
    app.history.extend([("user", "Назови три буквы."), ("assistant", first)])
    assert turn(app, "Повтори, что ты ответила.")["text"] == first
    for text in [
        "код 3582",
        "не сохраняй это",
        "секрет",
        "ЗАПОМНИ ЭТО",
        "x@example.test",
        "окно <|",
    ]:
        assert not grounding.retainable(first + " " + text, assistant=True)


def test_alternative_with_explicit_shared_form_preserves_prefix():
    class Encoder:
        def tokenize(self, text):
            return [32, 39, 41] if text.strip() == "Звонкий колокольчик" else [77]

    logits = np.full(END + 1, -100.0, np.float32)
    logits[32], logits[91] = 5.0, 4.0
    h = [("assistant", "Звонкий колокольчик")]
    for request in [
        "Ещё один вариант с той же фразой.",
        "Ещё пример с тем же именем.",
        "Другой вариант, оставь первое слово «Звонкий».",
    ]:
        assert Response(Encoder(), request, h, 80).choose(logits, []) == 32
    assert Response(Encoder(), "Ещё вариант.", h, 80).choose(logits, []) == 91
