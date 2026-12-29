import random
from fractions import Fraction
from pathlib import Path

import pytest

from shira.grounding_math import answer, calculate
from shira.worker import Local


@pytest.mark.parametrize(
    "text,value",
    [
        ("Ши́ро, скажи, сколько будет тридцать семь плюс восемнадцать?", 55),
        ("Сколько будет восемьдесят две минус сто тридцать два", -50),
        ("вычисли: 4,5 умножить на 2 плюс 3", 12),
        ("реши пример (8 + 1) × (−2 + 9)", 63),
        ("Двадцать один разделить на семь минус три", 0),
        ("Двенадцать умножить на три разделить на четыре", 9),
        (
            "Широ, посчитай, двести тридцать четыре плюс двести тридцать пять, пожалуйста.",
            469,
        ),
        ("открыть скобку сто плюс сорок закрыть скобку поделить на двадцать", 7),
        ("8/2", 4),
        ("7-23", -16),
        ("Сколько получится два минус минус два?", 4),
        ("Сколько выйдет 0.1 + 0.2?", Fraction(3, 10)),
        ("Две семнадцать плюс сто", None),
        ("999999-34=", 999965),
        ("123+4*5÷(2+3)", 127),
        ("пять тысяч плюс одна", None),
        ("1+1=3", None),
        ("Девять умножить на минус четыре", -36),
    ],
)
def test_calculate(text, value):
    if value is None:
        assert answer(text) is None
    else:
        assert calculate(text) == value


@pytest.mark.parametrize(
    "text",
    [
        "два",
        "Покажи сумму",
        "10+5 рублей",
        "Сколько будет 8 + 3 в минутах?",
        "2 плюс три часа",
        "пять и сорок",
        "заказ 35-86",
        "25/12/2026",
        "2026-12-30",
        "За мной двое, плюс ещё трое",
        "запомни 3 + 6",
        "пять минус",
        "семнадцать пять плюс два",
        "восемь минус тридцать два и скажи привет",
        "«Сколько будет 9+3»",
        "стоп 4+3",
        "1/0 2",
        "1 / (2-2)(",
        "20+010",
        "2**3",
        "5.6.7+1",
        "",
        None,
        12,
        "__import__('os')",
        "два+" * 300,
        "1+" * 19 + "2",
        "(" * 14 + "1+1" + ")" * 14,
        "1 + 1e7",
        "6:00",
        "1,5,5",
        "2 + 3 > 2",
        "10==",
        "100+2 +040",
        "12 345 678",
        "позвони +7 985 555 66 77",
        "8/2 затем открой браузер",
    ],
)
def test_reject(text):
    assert answer(text) is None


def test_fraction_and_zero_are_spoken():
    assert answer("1/2") == "Получается половина."
    assert answer("5/7") == "Получается дробь. Числитель 5, знаменатель 7."
    assert answer("1-6") == "Получается минус 5."
    assert answer("7/(4-4)") == "На ноль делить нельзя."
    assert (
        answer("999999*999999")
        == "Результат выходит за пределы голосового калькулятора."
    )


def test_random_precedence():
    rng = random.Random(9091)
    for _ in range(400):
        a, b, c, d, e = rng.sample(range(1, 300), 5)
        assert calculate(f"({a}-{b})*{c}+{d}/{e}") == (a - b) * c + Fraction(d, e)
        assert calculate(f"{a}-{b}*{c}+{d}/{e}") == a - b * c + Fraction(d, e)


def test_read_only_route(tmp_path):
    events = []
    app = Local(Path(".local/models"), Path("models"), tmp_path, None, events.append)
    try:
        for op in ("ask", "comment"):
            req = {
                "cmd": op,
                "id": 3,
                "text": "Сколько будет тридцать семь плюс восемнадцать?",
            }
            if op == "comment":
                req["race"] = [2, 0, 0, 1, 0, 100]
            app.command(req)
            assert events[-1]["text"] == "Получается 55."
            assert not events[-1].get("action")
            assert not app.actions.task and app.generator is None
    finally:
        app.close()


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Сколько будет одна треть плюс две трети?", 1),
        ("две пятых плюс одна пятая", Fraction(3, 5)),
        ("три четверти умножить на двенадцать", 9),
        ("три четвертых умножить на восемь", 6),
        ("три целых пятнадцать сотых минус 0,15", 3),
        ("ноль целых три десятых плюс семь десятых", 1),
        ("одна сотая плюс девяносто девять сотых", 1),
        ("минус четыре девятых разделить на две трети", Fraction(-2, 3)),
        ("четверть плюс половина", Fraction(3, 4)),
        ("1/2 - 1/8", Fraction(3, 8)),
    ],
)
def test_spoken_fraction(text, expected):
    assert calculate(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "одна целая пять пятых плюс три",
        "ноль целых десять десятых минус восемь",
        "одна четверть четверть плюс один",
        "три четверти часа плюс четверть часа",
        "Сколько будет 2026-10-12?",
        "две целых плюс восемь",
    ],
)
def test_broken_or_other(text):
    assert answer(text) is None
