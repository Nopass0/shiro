"""Условие применяется к каждой паре, даже при нулевой суммарной разнице."""

import json
import random
from decimal import Decimal as D

import pytest

from integrations.office.reconcile import STATES, process
from shira.deskwork.office import read_book
from tests.test_office_reconcile import blob, item, request


def rule(test, cutoff=None, unit="", draft=True):
    return {"test": test, "unit": unit, "cutoff": cutoff, "draft": draft}


def filter_request(a, b, condition, **options):
    req = json.loads(request(a, b, **options))
    req["condition"] = condition
    return process(json.dumps(req, ensure_ascii=False).encode())


def filtered(a, b, condition, **options):
    result = filter_request(a, b, condition, **options)
    assert result["ok"], result
    comp = result["comparison"]
    subset = comp["subset"]
    assert subset["query"] == condition
    assert bool(comp["audit"]) == bool(condition["draft"] and subset["count"])
    book = read_book(blob(comp["output"]))
    rows = [r for k, v in book.items() if k.startswith("Отбор") for r in v[1:]]
    assert len(rows) == subset["count"]
    assert book["Итоги"][-1] == ["Подходит строк", len(rows)]
    return comp, rows


def bills():
    a = item(
        "Позиция;Счёт ₽\nПервый;1,00\nВторой;-95\nТретий;-45,22\nЧетвёртый;-65,87\nПятый;90,33\nДругой;12\nИтого;10\n"
    )
    b = item(
        [
            ["Ключ", "Платёж руб."],
            ["Второй", 5],
            ["Первый", -99],
            ["Третий", D("-145.23")],
            ["Четвёртый", D("34.14")],
            ["Пятый", D("90.33")],
            ["Новый", 12],
            ["Итого", 0],
        ]
    )
    return a, b


@pytest.mark.parametrize(
    ("kind", "keys"),
    [
        ("abs_gt", ["Третий", "Четвёртый"]),
        ("abs_ge", ["Первый", "Второй", "Третий", "Четвёртый"]),
        ("rise_gt", ["Четвёртый"]),
        ("drop_gt", ["Третий"]),
    ],
)
def test_exact_hundredths_even_for_cancelling_changes(kind, keys):
    res, rows = filtered(*bills(), rule(kind, 10000, "₽"))
    assert res["totals"][2] == 0
    assert res["review"] == 8
    assert [r[0] for r in rows] == keys
    assert res["subset"]["differences"] == [-10000, 10000, -10001, 10001]
    assert [r[0] for r in res["sample"]] == keys
    assert len(read_book(blob(res["output"]))["Сверка"]) == 8
    assert read_book(blob(res["audit"])) == {
        "Сверка": [
            ["Что проверить", "Число записей"],
            ["Разницы по условию", len(keys)],
        ]
    }


def test_zero_matches_never_prepares_a_draft_for_other_unmatched_categories():
    res, rows = filtered(*bills(), rule("abs_gt", 10001, "₽"))
    assert not rows and not res["sample"] and not res["audit"]
    assert set(read_book(blob(res["output"]))) == {"Сверка", "Итоги"}
    assert res["review"] == 8
    # Та же книга, но без поручения о письме
    res, rows = filtered(*bills(), rule("abs_ge", 10001, "₽", False))
    assert len(rows) == 2 and res["audit"] is None


@pytest.mark.parametrize(
    ("test", "category", "keys"),
    [
        ("left", 2, ["010"]),
        ("right", 3, ["0100"]),
        ("duplicates", 4, ["020"] * 3),
        ("unkeyed", 5, [None]),
        ("missing", 6, ["030"]),
    ],
)
def test_no_join_on_ambiguous_pairs_and_draft_contains_only_counts(
    test, category, keys
):
    a = item("Артикул;Остаток шт\n010;11\n020;20\n020;30\n030;40\n;1\n")
    b = item([["Код", "Количество шт"], ["020", 8], ["0100", 10], ["030", None]])
    res, rows = filtered(a, b, rule(test))
    assert res["counts"] == [0, 0, 1, 1, 3, 1, 1]
    assert [r[0] for r in rows] == keys
    assert all(r[1] == STATES[category] and r[-1] is None for r in rows)
    assert not res["subset"]["differences"]
    assert read_book(blob(res["audit"])) == {
        "Сверка": [["Что проверить", "Число записей"], [STATES[category], len(keys)]]
    }


@pytest.mark.parametrize(
    "query",
    [
        None,
        {},
        [],
        True,
        rule("x"),
        rule("abs_gt", 10, "шт"),
        rule("abs_ge", 0, "₽"),
        rule("abs_gt", 0, "€"),
        rule("rise_gt", True, "₽"),
        rule("drop_gt", -1, "₽"),
        rule("abs_ge", 10**15, "₽"),
        rule("abs_gt", "50", "₽"),
        rule("left", 0, "₽"),
        rule("left", draft="да"),
        dict(rule("right"), send=True),
        rule("abs_gt", 0.0, "₽"),
    ],
)
def test_uncertain_instruction_and_incompatible_units_never_emit_any_bytes(query):
    assert filter_request(*bills(), query, confirm=True)["ok"] is False


def test_implicit_units_cannot_authorize_ruble_threshold():
    a = item("Код;Остаток шт\nA;18\n")
    assert not filter_request(a, a, rule("abs_gt", 5, "шт"))["ok"]
    b = item("Код;Остаток\nA;18\n")
    assert not filter_request(b, b, rule("abs_gt", 1, "₽"), confirm=True)["ok"]
    assert not filter_request(
        b, b, rule("abs_gt", 1, "₽"), confirm=True, mapping="suggest"
    )["ok"]


def test_sampling_skips_unselected_rows_and_keeps_full_sorted_join():
    rng = random.Random(58312)
    first = [(f"X{i:03}", rng.randrange(-9999, 10000)) for i in range(72)]
    changes = [0] * 20 + list(range(-26, 26))
    other = [[v + delta, key] for (key, v), delta in zip(first, changes, strict=True)]
    rng.shuffle(other)
    a = item([["ID", "Платёж, €"], *[list(p) for p in first]])
    b = item([["Объём, евро", "ID"], *other])
    for kind in ("abs_gt", "abs_ge", "rise_gt", "drop_gt"):
        for n in [4, 25]:
            res, rows = filtered(
                a, b, rule(kind, n * 100, "€"), mapping=[[0, 1], [1, 0]]
            )
            expected = [
                key
                for (key, _), v in zip(first, changes, strict=True)
                if {
                    "abs_gt": abs(v) > n,
                    "abs_ge": abs(v) >= n,
                    "rise_gt": v > n,
                    "drop_gt": v < -n,
                }[kind]
            ]
            assert [r[0] for r in rows] == expected
            assert [r[0] for r in res["sample"]] == expected[:10]


@pytest.mark.parametrize(
    ("unit", "word", "other"),
    [
        ("м", "метров", "см"),
        ("см", "сантиметра", "м"),
        ("км", "километров", "м"),
        ("мин", "минуты", "ч"),
        ("дн", "дня", "мин"),
    ],
)
def test_distance_and_time_keep_exact_unit_and_boundary(unit, word, other):
    a = item(f"Номер;План {unit}\nI;1,00 {unit}\nII;3,00\nIII;4,05\n")
    b = item(
        [
            ["Код", f"Факт ({word})"],
            ["III", D("3.04")],
            ["II", D("4.00")],
            ["I", D("1.50")],
        ]
    )
    res, rows = filtered(a, b, rule("abs_gt", 100, unit))
    assert res["unit"] == unit and not res["unit_confirmed"]
    assert [r[0] for r in rows] == ["III"]
    assert not filter_request(a, b, rule("abs_gt", 100, other), confirm=True)["ok"]
    mixed = item(f"Номер;План {unit}\nI;1,00 {other}\n")
    assert not filter_request(mixed, b, rule("abs_gt", 100, unit), confirm=True)["ok"]
    changed = item(f"Номер;План {other}\nI;1,00\n")
    assert not filter_request(changed, b, rule("abs_gt", 100, unit), confirm=True)["ok"]
