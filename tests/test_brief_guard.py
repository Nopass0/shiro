"""Reviewable source evidence, authorization boundaries, and model dependence."""

import pytest

from bench.brief import Lexical, compare, evaluate
from bench.brief_cases import ellipses, ordinary
from shira.brief import Brief

BASE = "Открой последний согласованный реестр. Проект Арена, отправитель База."


@pytest.mark.parametrize(
    "tail",
    [
        " Согласованные выпуски исключи.",
        " Согласованные сообщения пропусти.",
        " Проведи заодно денежный перевод.",
        " Ничего не делай.",
        " Ты сам отправишь письмо.",
        " Книгу составь по самым старым версиям.",
    ],
)
def test_rejected_scope_cannot_be_authorized_by_an_earlier_clause(tail):
    result = Brief().parse(BASE + tail)
    assert not result["steps"] and not result["end"]


def test_reading_summary_must_not_imply_permission_to_write():
    q = next(r["text"] for r in ordinary(1) if r["end"] == 27)
    p = Brief()
    for phrase in ("Книгу не записывай.", "Книгу пока не сохраняй.", "Без книги."):
        result = p.parse(q + " " + phrase)
        assert result["end"] == 27
        assert result["steps"][-1] == "summary"


@pytest.mark.parametrize(
    "text",
    [
        "Проект Океан. Кто прислал конкретно, я забыл. Покажи последний согласованный реестр.",
        "Проект Волна, отправитель Источник. Открой последний реестр, о согласовании пока не знаю.",
        "Собери книгу в этой смене.",
    ],
)
def test_unknown_conditions_require_a_question(text):
    result = Brief().parse(text)
    assert result["status"] == "ask" and result["missing"]
    assert not result["steps"] and not result["end"]


def test_model_contributes_to_implicit_goals_without_invoking_an_executor():
    p = Brief()
    scored = evaluate(p, ellipses())
    p.reader = Lexical()
    raw = evaluate(p, ellipses())
    assert scored["wrong_ready"] == raw["wrong_ready"] == 0
    assert scored["exact"] >= raw["exact"] + 8


def test_wrong_end_and_false_ready_count_as_errors():
    p = Brief()
    out = p.parse(BASE)
    assert compare({"goal": "shift", "end": 1}, out) == "overrun"
    assert compare({"goal": "blocked"}, out) == "false_ready"
    assert compare({"goal": "shift", "end": 8, "values": {}}, out) == "wrong_variables"


def test_copula_is_not_a_part_of_the_name():
    p = Brief()
    for phrase in ("есть", "был", "имеется"):
        text = f"У проекта Северный склад {phrase} последний согласованный реестр. Отправитель в письме Группа учёта."
        proposal = p.parse(text)
        assert proposal["end"] == 8
        assert proposal["vars"] == {
            "project": "Северный склад",
            "sender": "Группа учёта",
        }


def test_first_person_recovery_is_reserved_for_the_user():
    p = Brief()
    for ending in (
        "Копией займусь сама.",
        "Восстановлю данные сам.",
        "Резерв восстановлю самостоятельно.",
    ):
        proposal = p.parse(BASE + " Скачай и проверь оба файла. " + ending)
        assert proposal["end"] == 10 and "recovery" not in proposal["steps"]
