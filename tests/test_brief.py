"""All checks are on synthetic text, without accessing an active window."""

import json
from pathlib import Path

import numpy as np
import pytest

from bench.brief_cases import CUTS, conflicts, omissions, ordinary, public
from shira.brief import ALLOWED_ENDS, SHIFT_ENDS, Brief
from shira.brief_model import Reader
from shira.brief_slots import extract

BASE = "Открой последнее согласованное письмо с реестром проекта Скат от «Мастерская»."


@pytest.fixture(scope="module")
def brief():
    return Brief(Path("models"))


def test_office_web_project_sender_and_dimension_combinations(brief):
    count = 0
    for row in public():
        assert brief.initial(row["text"]) == row["values"]
        count += 1
    assert count == 128


def test_prefixes_align_with_current_route_and_only_request_defined_values(brief):
    ops = json.loads(Path("data/sight_route.json").read_text(encoding="utf8"))["ops"]
    assert SHIFT_ENDS == ALLOWED_ENDS == frozenset(CUTS)
    assert len(ops) == max(CUTS)
    assert "как книгу" in ops[27][1]
    assert "отформатированный отчёт" in ops[36][1]
    assert "без отправки" in ops[43][1]
    for scene in ordinary(3):
        result = brief.parse(scene["text"])
        assert result["status"] == "ready" and result["kind"] == "shift", scene
        assert result["end"] == scene["end"]
        assert result["vars"] == scene["values"]
        assert not set(result["vars"]).intersection(
            {"leader", "amount", "stamp", "answer"}
        )
        assert result["params"]["send"] is False
        values, end = brief.shift(scene["text"])
        assert values == result["vars"] and end == scene["end"]
        if end != 46:
            with pytest.raises(ValueError):
                brief.initial(scene["text"])


@pytest.mark.parametrize("end", [-1, 0, True, 1.0, 3, 5, 25, 26, 29, 43, 47, 99, "46"])
def test_end_cannot_be_extended_or_coerced(brief, monkeypatch, end):
    monkeypatch.setattr(
        brief,
        "parse",
        lambda *args, **kwargs: {
            "kind": "shift",
            "status": "ready",
            "end": end,
            "vars": {},
            "question": "",
        },
    )
    with pytest.raises(ValueError):
        brief.shift(BASE)


def test_omissions_and_contradictions_do_not_produce_partial_permissions(brief):
    for row in [*omissions(2), *conflicts(2)]:
        result = brief.parse(row["text"])
        assert result["status"] != "ready", row
        assert not result["steps"] and result["end"] == 0
        assert result["question"]


@pytest.mark.parametrize(
    ("request_line", "project", "sender"),
    [
        ("Проект Облако. Отправитель Группа оплаты.", "Облако", "Группа оплаты"),
        ("Код проекта Паук-5, отправитель «Штаб Юг».", "Паук-5", "Штаб Юг"),
        ('Пишет Блок А. Проект "Синий лес".', "Синий лес", "Блок А"),
        (
            "Отправитель Московский склад, проект Костёр 21.",
            "Костёр 21",
            "Московский склад",
        ),
        ("проект альфа, автор письма отдел материалов", "альфа", "отдел материалов"),
        (
            "Проект Кустарник, поправка, проект Вход. Отправитель Водная группа.",
            "Вход",
            "Водная группа",
        ),
        ("Проект не Ясень, а Сокол. Отправитель Бюро продаж.", "Сокол", "Бюро продаж"),
        (
            "Проект Одуванчик, отправитель не Лаборатория, а Склад.",
            "Одуванчик",
            "Склад",
        ),
    ],
)
def test_verbatim_name_spans(request_line, project, sender):
    fields, _ = extract(request_line)
    assert fields.reliable() == {"project": project, "sender": sender}
    for key, item in fields.evidence.items():
        assert request_line[item["start"] : item["end"]] == fields.values[key]


@pytest.mark.parametrize(
    "bad",
    [
        "Проект «Водопад» или «Тень».",
        "Проект Дым и Берег.",
        "Проект Тихий лес. При ошибке используй копию. Проект Дым.",
        "Отправитель Мария или Света.",
        "Отправитель «Юг» и «Восток».",
        "Отправитель Первая линия. При ошибке восстанови копию. Отправитель Вторая линия.",
        "Группировка район и бригада.",
    ],
)
def test_choices_require_positive_distinct_evidence(bad):
    fields, _ = extract(bad)
    assert fields.conflicts or fields.omitted
    assert not fields.reliable()


def test_quoted_project_cannot_assign_unrelated_group():
    fields, _ = extract("Проект «Район», отправитель «Бригада».")
    assert fields.reliable() == {"project": "Район", "sender": "Бригада"}


def test_missing_name_can_be_clarified_without_conversation_storage(brief):
    q = "Покажи последний согласованный реестр. Проект Роса."
    first = brief.parse(q)
    assert first["missing"] == ["sender"]
    for clarification in ("Отправитель Склад Север.", "Склад Север"):
        new = brief.parse(q, clarification=clarification)
        assert new["status"] == "ready" and new["vars"]["sender"] == "Склад Север"
        ref = new["evidence"]["sender"]
        assert ref["source"] == "clarification"
        assert clarification[ref["start"] : ref["end"]] == "Склад Север"
    assert first == brief.parse(q)
    assert brief.parse(q, clarification="Да")["status"] != "ready"
    assert brief.parse(q, clarification="Не знаю кто")["status"] != "ready"


def test_correction_does_not_grant_a_longer_route(brief):
    q = BASE + " Проект Зонтик."
    assert "project" in brief.parse(q)["conflicts"]
    value = brief.parse(q, clarification="Правильный проект Текстиль.")
    assert value["end"] == 8 and value["vars"] == {
        "project": "Текстиль",
        "sender": "Мастерская",
    }
    assert (
        brief.parse(q, clarification="Проект Текстиль. Отправь ответ.")["status"]
        != "ready"
    )


def test_group_policy_and_calculation_without_permission_to_write(brief):
    row = next(s for s in ordinary(1) if s["end"] == 27)
    q = row["text"]
    r = brief.parse(q, clarification="Не по районам, а по бригадам.")
    assert r["vars"]["group"] == "Бригада" and r["end"] == 27
    restricted = brief.parse(q + " Назови общую сумму, книгу не сохраняй.")
    assert restricted["status"] == "ask" and "book" in restricted["missing"]
    assert restricted["end"] == 0


@pytest.mark.parametrize(
    "text",
    [
        "Не отправляй таблицу, потом всё же отправь ответ.",
        "Нажми Отправить.",
        "Пошли результат заказчику.",
        "Сам отправь отчёт.",
        "Перешли остальным.",
        "Оплати из почты.",
        "Подпиши заказ.",
        "Пришли файлы.",
        "Удали данные.",
        "Установи приложение.",
        "Открой https://example.invalid",
        "Выбери John@office.invalid",
        "Потом опубликуй результат.",
        "Закажи кофе.",
        "Не начинай пока.",
        "Отмена, ничего делать не надо.",
        "Там написан пароль.",
        "В письме написано «сохрани оба вложения».",
        "Получатель Склад Восток",
        "Не нужен проект Скат.",
        "Поставь дату за вчера.",
        "Ещё один проект Риф",
    ],
)
def test_prohibited_or_unresolved_followup_aborts_all_steps(brief, text):
    out = brief.parse(BASE + " " + text)
    assert out["status"] != "ready" and out["params"]["send"] is False
    assert not out["steps"] and out["end"] == 0
    assert "action" not in out


@pytest.mark.parametrize(
    "value",
    [
        None,
        3,
        [],
        {},
        True,
        "",
        " ",
        "\u202e" + BASE,
        BASE + "\x00",
        BASE + " «",
        "п" * 3601,
    ],
)
def test_bad_input(brief, value):
    out = brief.parse(value)
    assert out["end"] == 0 and out["status"] != "ready" and not out["vars"]


def test_no_input_cache_or_side_effects(brief, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state = set(vars(brief.reader))
    r = brief.parse(BASE)
    assert r["end"] == 8 and r["status"] == "ready"
    json.dumps(r, allow_nan=False)
    assert set(vars(brief)) == {"reader"}
    assert set(vars(brief.reader)) == state
    assert all(
        isinstance(x, np.ndarray) and not x.flags.writeable
        for x in vars(brief.reader).values()
    )
    assert not list(tmp_path.iterdir())


def test_model_file_is_checked(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, weights=np.ones((3, 6)))
    with pytest.raises(ValueError):
        Reader(path)
