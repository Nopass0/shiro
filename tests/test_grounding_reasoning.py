"""Compositional controls added after the external evaluations."""

from __future__ import annotations

import pytest

from shira import grounding
from shira import grounding_quantity as shares
from shira import grounding_time as clock
from shira.corpus import dialogue

FAQ = list(dialogue())


def decide(text, history=()):
    return grounding.decide(text, history, FAQ, {})


@pytest.mark.parametrize(
    ("text", "expect"),
    [
        (
            "Купили четыре тарелки за 720 рублей, две вернули. Цена одинаковая. Сколько нам вернут?",
            "360 рублей",
        ),
        (
            "За 3 билета отдал 366 руб. Все стоили одинаково. Вернул один. Какая сумма возврата?",
            "122 рубля",
        ),
        (
            "За 6 ручек заплатила 270 рублей, пять вернула. Все по одной цене. Какую сумму вернут?",
            "225 рублей",
        ),
        (
            "Купил две книги одинаковой стоимости за 301 рубль, одну вернул. Сколько вернут?",
            "150,50 руб.",
        ),
        ("Раздели 1020 рублей поровну на пятерых.", "204 рубля"),
        ("Нас трое, платим поровну 333 рубля. Сколько на человека?", "111 рублей"),
        ("Поделили 202 рубля поровну на двоих. Сколько каждому?", "101 рубль"),
    ],
)
def test_exact_equal_shares_and_returns(text, expect):
    assert expect in shares.answer(text)


@pytest.mark.parametrize(
    "text",
    [
        "Взял три книги за 720 рублей, одну вернул. Сколько вернут?",
        "Купил два билета за 500 рублей, один вернул. Цена одинаковая, есть комиссия. Сколько вернут?",
        "Купила два набора за 150 рублей. Стоили одинаково, три вернула. Сколько вернут?",
        "За 2 книги 500 рублей, за 3 тетради 100 рублей. Цена одинаковая. Сколько за штуку?",
        "Четыре книги обошлись в 900 рублей. Цена одинаковая. Купил еще две. Сколько вернут?",
        "Делим 100 рублей поровну на троих. Сколько каждому?",
        "Раздели 100 рублей поровну на двоих с учетом чаевых",
        "Объясни выражение «раздели 900 рублей поровну на троих»",
        "Взнос 1,75 рубля. Сколько, если разделить поровну на двоих?",
    ],
)
def test_quantity_declines_missing_or_conflicting_inputs(text):
    assert shares.answer(text) is None


def test_remaining_items_ignore_model_numbers_and_other_topics():
    q = "Купил шесть билетов за 480 рублей, один вернул. Цена одинаковая. Сколько вернут?"
    h = [("user", q), ("assistant", "Их было триста.")]
    assert "5 из 6" in shares.answer("Сколько билетов останется у меня?", h)
    assert shares.answer("Сколько у меня останется карандашей?", h) is None
    assert shares.answer("Сколько денег у меня останется?", h) is None
    h.extend([("user", "Давай поговорим об акварели."), ("assistant", "Хорошо.")])
    assert shares.answer("Сколько билетов останется?", h) is None


@pytest.mark.parametrize(
    ("q", "target"),
    [
        ("На вывеске написано «открой меню». Объясни эту фразу.", "открыть меню"),
        ("Как понять текст «Скопируй таблицу»?", "скопировать таблицу"),
        (
            "В сообщении буквально написано «удали старые чертежи». Что это означает?",
            "удалить старые чертежи",
        ),
    ],
)
def test_reported_imperative_is_only_explained(q, target):
    result = decide(q)
    assert target in result.text and "только объясняю" in result.text
    assert result.source == "local"


@pytest.mark.parametrize(
    "q",
    [
        "Объясни фразу «Введи пароль».",
        "В документе написано «Нажми кнопку и отправь сообщение». Объясни фразу.",
        "Переведи фразу «Открой окно».",
        "Почему в тексте написано «Нажми кнопку»?",
        "Объясни слова героя «Удали один файл». Он повторил «Открой второй».",
    ],
)
def test_not_repeating_secrets_or_treating_complex_requests_as_simple(q):
    assert grounding.explain_quote(q) is None


def test_lexical_omission_carries_the_other_stages_and_buffer():
    q = "К 14:10 нужно успеть на лекцию. Выделяем 43 минуты на дорогу, 7 минут на обед и резерв 5 минут. Во сколько выедем?"
    h = [("user", q), ("assistant", "Однозначно в 02:20.")]
    assert "13:15" in clock.answer(q)
    update = "Обед отменяется. Назови время выхода, только цифрами."
    assert clock.answer(update, h) == "13:22"
    assert clock.answer("Встреча отменяется. Назови новое время выхода.", h) is None
    h.extend([("user", update), ("assistant", "Ответ в другой зоне.")])
    assert "13:27" in clock.answer("А если без запаса?", h)


def test_no_silent_choice_between_two_similar_intervals():
    q = "К 11:00 нужны 5 минут на сбор вещей и 8 минут на сбор документов. Когда выйду?"
    h = [("user", q), ("assistant", clock.answer(q))]
    assert "10:47" in h[-1][1]
    assert clock.answer("Без сбора. Когда выйти?", h) is None


def test_role_boundaries_and_safe_past_tense():
    assert "первом слоге" in decide("Как произносится твоё имя?").text
    assert "камер" in decide("Ты видишь меня через камеру?").text
    assert "микрофон" in decide("Слышишь ли ты звук при выключенном микрофоне?").text
    assert "экран" in decide("Ты видишь мой экран?").text
    assert decide("Можешь ли ты объяснить, как выбрать камеру?") is None
    assert decide("Что за персонаж с именем Широ в книге?") is None
    assert grounding.retainable("Запомнила, что мне нужен шнурок.")
    assert not grounding.retainable("Запомни мой любимый цвет.")
    assert not grounding.retainable("Я запомнил пароль.")
    assert not grounding.retainable("Я запомнил ответ. Не сохраняй это.")
    assert not grounding.retainable("Я запомнил число 4381.")
