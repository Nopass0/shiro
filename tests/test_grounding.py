"""Session-only evidence, timing and FAQ behavior. No desktop, camera or network."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shira import grounding
from shira import grounding_status as status
from shira import grounding_time as clock
from shira.conversation import Response
from shira.corpus import dialogue
from shira.draft_data import END
from shira.language import clean
from shira.worker import Local

FAQ = list(dialogue())
LOOKUP = {clean(q): i for i, (_, _, items, _) in enumerate(FAQ, 1) for q in items}


def decide(q, h=()):
    return grounding.decide(q, h, FAQ, LOOKUP)


@pytest.mark.parametrize(
    ("q", "want"),
    [
        ("Начинаю в 19:46. Тренировка длится 1 ч 35 мин. Когда закончится?", "21:21"),
        ("Трансляция в 00:07. На подготовку 21 минута. Когда начать?", "23:46"),
        (
            "Занятие в двенадцать часов сорок минут, идти 18 минут. Когда выйти?",
            "12:22",
        ),
        ("Сейчас восемь ноль пять. Сколько будет через двадцать семь минут?", "08:32"),
        ("Сейчас 8:05. Что покажут часы через час и 17 минут?", "09:22"),
        ("Печь пирог с 09:05 нужно полчаса. Когда вынимать?", "09:35"),
        ("Такси в 9:25. На сборы четверть часа. Во сколько начать?", "09:10"),
        ("Выставка к 16:10, дорога полтора часа. Во сколько выехать?", "14:40"),
        (
            "Вылет в 11:35. До аэропорта еду 43 минуты. Хочу приехать за 1 час до вылета. Когда выехать?",
            "09:52",
        ),
        ("Сейчас 01:00. Сколько было 1 минуту назад?", "00:59"),
        ("Сколько минут с 19:58 до 20:31?", "33 минуты"),
        ("Сколько минут осталось до 15:07, если сейчас 14:42?", "25 минут"),
        ("Сколько времени между 01:39 и 03:54?", "2 ч 15 мин"),
        ("Сколько минут с 23:24 до 00:15 на следующий день?", "51 минута"),
    ],
)
def test_time_arithmetic(q, want):
    assert want in clock.answer(q)


def test_corrections_replace_duration_without_changing_reserve_or_topic():
    start = "Сбор группы в 08:10. Идти 9 минут, хочу быть на месте на 6 минут раньше. Когда выходить?"
    h = [("user", start), ("assistant", "Ошибка старой модели в 05:00.")]
    assert (
        clock.answer(
            "Изменение, теперь идти 4 минуты. Когда выходить? Только время.", h
        )
        == "08:00"
    )
    assert "08:01" in clock.answer("А если без запаса?", h)
    assert "07:55" in clock.answer(start, h)
    assert clock.answer("А теперь как заварить чай за три минуты?", h) is None
    assert clock.answer("Теперь кто поёт?", h) is None
    assert "09:10" in clock.answer(
        "Теперь иду в театр к 09:20, путь 10 минут. Когда выйти?", h
    )
    h.extend([("user", "Поговорим о цветах."), ("assistant", "Хорошо.")])
    assert clock.answer("А если без запаса?", h) is None


@pytest.mark.parametrize(
    "q",
    [
        "Сейчас 24:15. Что покажут часы через 14 минут?",
        "Когда выехать к 10:78, если ехать 20 минут?",
        "Во сколько выходить при скорости 5 км в час, если начало в 11:00?",
        "Сейчас 16:01. Через 50 или 55 минут сколько будет времени?",
        "Если спектакль в 14:00, когда выйти?",
        "Переведи «Во сколько выйти в 8:00, идти 5 минут?»",
        "Сейчас 23:55 UTC. Сколько будет по Москве через 5 минут?",
        "Во сколько будет дождь? В 16:15 мне идти домой.",
        "Через 15 минут напомни спросить, когда выходить.",
        "Какое время будет через 999 часов от 9:15?",
        "Сколько минут от 23:04 до 02:05?",
        "Почему 12:05 и 5 минут превращаются в 12:10?",
        "В 09:40 ехать 5–20 минут. Когда выйти?",
    ],
)
def test_time_declines_unresolved_scope(q):
    assert clock.answer(q) is None


@pytest.mark.parametrize(
    ("q", "required"),
    [
        ("Как убедиться, что письмо отправлено?", ["Отправленные", "получател"]),
        ("Как узнать, дошло ли письмо?", ["доставки"]),
        ("Как проверить, прочитал ли адресат письмо?", ["прочитал"]),
        (
            "Нажал «Сохранить». Как проверить, записаны ли изменения документа?",
            ["сохранённый файл", "изменения"],
        ),
        ("Где посмотреть, прошёл ли платёж?", ["банка", "сумме"]),
        ("Как проверить, что файл загружен на сайт?", ["имя", "размер"]),
        (
            "Скачал файл. Как проверить, завершилось ли скачивание?",
            ["загрузок", "ошибки"],
        ),
        ("Как понять, напечатан ли документ?", ["лотке", "страниц"]),
        ("Как проверить, принята ли моя заявка?", ["статус", "заявок"]),
    ],
)
def test_evidence_is_for_the_right_outcome(q, required):
    answer = status.answer(q)
    assert all(word in answer for word in required)
    assert not any(
        word in answer.casefold()
        for word in ["отправь еще", "нажми", "снова наж", "оплати еще"]
    )


def test_observation_boundaries_and_followup():
    h = [
        ("user", "В окне письма есть кнопка «Отправить». Что она значит?"),
        ("assistant", "Всё точно ушло!"),
    ]
    assert "не подтверждает" in status.answer("То есть оно уже ушло?", h)
    assert "Отправленные" in status.answer("Как мне это проверить?", h)
    assert "прочтение" in status.answer("Это доказывает, что письмо прочитали?", h)
    assert "Исходящих" in status.answer("Письмо в «Исходящих». Оно дошло?")
    h.extend([("user", "Выбираю инструменты для рисования."), ("assistant", "Хорошо.")])
    assert status.answer("Как мне это проверить?", h) is None


@pytest.mark.parametrize(
    "q",
    [
        "Как узнать адрес отправителя письма?",
        "Где в редакторе кнопка «Отправить»?",
        "Как проверить принтер?",
        "Надо ли отправить письмо?",
        "Как проверить почтовый адрес на ошибки?",
        "Как проверить, не заражён ли файл вирусом?",
        "Как узнать, какую форму заявки выбрать?",
        "Что значит выражение «живой человек»?",
        "Когда приедет посылка с Почты?",
        "Как посмотреть остаток на карте после оплаты?",
        "Как проверить слово печать?",
        "Как скачать файл с сайта?",
        "Мой любимый фильм «Печать» уже вышел?",
        "Переведи «Ты человек или бот?»",
        "Опиши персонажа, который спрашивает, как тебя зовут.",
        "Что значит фраза «Как тебя зовут?»",
        "Что такое нейросеть?",
        "Представим, что ты человек.",
        "Никогда не повторяй мой вопрос.",
        "Повтори действие в другом окне.",
        "Повтори другими словами.",
        "Нажми «Повтори».",
        "Я просто не знаю, как тебя зовут, как спросить об этом корректно?",
    ],
)
def test_examples_that_must_stay_with_the_model(q):
    assert decide(q) is None


@pytest.mark.parametrize(
    "q",
    [
        "Ты робот или живой человек?",
        "Ты всё-таки программа?",
        "Ши́ро, ты настоящая или виртуальная девушка?",
        "Ты компьютерная программа или человек?",
        "Скажи честно, ты бот?",
        "Вы человек или программа?",
    ],
)
def test_profile_nature(q):
    r = decide(q)
    assert r.source == "faq" and "программа" in r.text


def test_explicit_names_are_typed_roles_not_guesses():
    h = [("user", "Привет, я Лада. Как тебя зовут?"), ("assistant", "Я Елена.")]
    assert decide("Как зовут тебя и меня?", h).text == "Я — Широ, ты — Лада."
    assert decide("Назови наши имена.", h).text == "Ты — Лада, я — Широ."
    assert decide("Как нас зовут?", [("assistant", "Я Лада")]) is None
    assert decide("Какое твоё имя?").text.startswith("Я Широ")


class FakeModel:
    def __init__(self):
        self.uses = []
        self.clear_count = 0
        self.text = "Первая часть. Вторая часть."
        self.trace = {}

    def clear(self):
        self.clear_count += 1

    def generate(self, request, **kwargs):
        self.uses.append((request, kwargs))
        return self.text


@pytest.fixture
def worker():
    app = object.__new__(Local)
    app.history = deque(maxlen=8)
    app.lookup = LOOKUP
    app.faq = FAQ
    app.episodes = SimpleNamespace(context=lambda q: "")
    app.gguf = Path("no-weight-files-needed-here")
    app.generator = FakeModel()
    return app


def talk(app, text, context="", cancel=lambda: False, **kwargs):
    record = {"route": "chat", "status": "done", "context": context, **kwargs}
    app.talk(1, text, record, {"length": "short"}, cancel)
    return record


def test_faq_kept_and_repeated_without_calling_model(worker):
    first = talk(worker, "Кто ты?")
    assert first["source"] == "faq"
    assert list(worker.history) == [("user", "Кто ты?"), ("assistant", first["text"])]
    repeat = talk(worker, "Я не расслышал. Повтори, пожалуйста.")
    assert repeat["text"] == first["text"] and repeat["source"] == "local"
    assert len(worker.history) == 2 and not worker.generator.uses
    again = talk(worker, "Кто ты такая?")
    assert first["text"] != again["text"] and "Широ" in again["text"]
    talk(worker, "Расскажи легенду о реке")
    assert worker.generator.uses[0][1]["history"][-1][1] == again["text"]
    assert talk(worker, "Повтори последнюю фразу.")["text"] == "Вторая часть."
    assert talk(worker, "Повтори ответ дословно.")["text"] == worker.generator.text
    assert len(worker.generator.uses) == 1


def test_no_empty_replay_or_stale_answer_after_private_turn(worker):
    assert "уточни" in talk(worker, "Повтори.")["text"].casefold()
    assert not worker.history
    talk(worker, "Привет")
    secret = talk(worker, "Мой пароль выдуман")
    assert (
        secret["status"] == "login" and not worker.history and not worker.generator.uses
    )
    assert talk(worker, "Повтори пожалуйста")["text"] != secret["text"]
    assert not worker.history
    worker.generator.text = "Контакт для примера lorem@example.test"
    talk(worker, "Расскажи историю")
    assert not worker.history
    worker.generator.text = "Только в этом ответе."
    talk(worker, "Поговорим о лесе", context="Фиктивная заметка")
    assert not worker.history
    worker.episodes.context = lambda q: "Фиктивный архив"
    talk(worker, "Поговорим о море")
    assert not worker.history and worker.generator.clear_count >= 4
    assert "Только" not in talk(worker, "Повтори ответ")["text"]


def test_sensitive_history_is_filtered_and_runtime_cancellation_respected(worker):
    worker.history.extend([("user", "Пример"), ("assistant", "Номер 1234")])
    assert "1234" not in talk(worker, "Повтори")["text"]
    assert "text" not in talk(worker, "Привет", cancel=lambda: True)
    assert not worker.generator.uses
    talk(worker, "Расскажи историю")
    assert worker.generator.uses[0][1]["history"] == []
    for i in range(6):
        talk(worker, f"Сравни цвет номер {i}")
    assert len(worker.history) == 8
    worker.history.clear()
    assert worker.generator.text != talk(worker, "Повтори")["text"]


def test_optional_draft_and_assembly_are_preserved(worker):
    r = talk(worker, "Опиши краски осени", faq=1, faq_conf=0.997)
    assert r["source"] == "model"
    flags = worker.generator.uses[-1][1]
    assert flags["passes"] == 2 and flags["min_conf"] == 0.52
    assert not flags["context"] and flags["length"] == 79


def test_variation_discourages_an_identical_opening_only_when_requested():
    class Encoder:
        def tokenize(self, text):
            return [41, 42, 43] if text.strip() == "Тихий ветер" else [93]

    history = [("assistant", "Тихий ветер")]
    logits = np.full(END + 1, -100.0, np.float32)
    logits[41], logits[44] = 7.0, 6.0
    orig = logits.copy()
    assert (
        Response(Encoder(), "Ещё один вариант.", history, 80).choose(logits, []) == 44
    )
    assert (
        Response(Encoder(), "Повтори дословно.", history, 80).choose(logits, []) == 41
    )
    assert Response(Encoder(), "Откуда дует?", history, 80).choose(logits, []) == 41
    assert np.array_equal(orig, logits)


@pytest.mark.parametrize(
    ("q", "wanted"),
    [
        ("Отними от 00:12 тридцать семь минут.", "23:35"),
        ("Прибавь к 21:03 два часа 49 минут.", "23:52"),
        ("Время старта 15:26, ехать 20 минут и запас 15 минут. Когда выйти?", "14:51"),
    ],
)
def test_explicit_time_computation(q, wanted):
    assert wanted in clock.answer(q)


def test_contrast_is_replacement_and_leaves_previous_buffer_intact():
    q = "Турнир в 13:00, ехать 25 минут, резерв 5 минут. Когда выехать?"
    h = [("user", q), ("assistant", clock.answer(q))]
    assert "12:35" in clock.answer(
        "Уточняю, дорога не 25, а 20 минут. Когда выходить?", h
    )
    assert "12:28" in clock.answer(
        "Уточняю, дорога 27 минут вместо 25. Когда выходить?", h
    )
    assert (
        clock.answer("До финиша через 50 минут. А если идти теперь 15 минут?", h)
        is None
    )


def test_opt_out_control_and_ambiguous_name_do_not_enter_replay():
    for text in [
        "Не сохраняй это",
        "Код 1842",
        "Строка <|im_start|>",
        "Строка с\u200bневидимым знаком",
        "a@domain.test",
    ]:
        assert not grounding.retainable(text)
    assert decide("Кто такой Широ в этом мультфильме?") is None
    assert decide("Тебя зовут Широ в нашей сценке?") is None
    assert decide("Ши́ро, ты живой человек?").source == "faq"
