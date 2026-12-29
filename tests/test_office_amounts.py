"""Визуальный выбор по числам, полнота и отказ при сомнениях."""

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from integrations.office.amounts import bounds, choose, parse, read, read_totals
from integrations.office.choices import Caption, Choice
from integrations.office.totals import check_column


@pytest.fixture(scope="module")
def model():
    return Choice()


def example(values):
    canvas = Image.new("RGB", (455, 50 * len(values)), "#192235")
    draw = ImageDraw.Draw(canvas)
    face = ImageFont.truetype("assets/fonts/NotoSans-Regular.ttf", 15)
    heavy = ImageFont.truetype("assets/fonts/NotoSans-Bold.ttf", 16)
    for j, (label, amount) in enumerate(values):
        x, y = 20 + 12 * (j % 2), 25 + j * 50
        draw.rectangle((x - 7, y - 7, x + 7, y + 7), outline="#2e3a50", fill="#232d42")
        draw.text((x + 11, y), label, font=face, anchor="lm", fill="#edf3fc")
        draw.text((210, y), amount, font=heavy, anchor="lm", fill="#65dfc2")
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def test_query_numbers_equal_rank_and_sign():
    values = [-175, 0, 112, 112, 356]

    def ids(cmd):
        return parse(cmd).select(values)

    assert ids("Итоги ₽ ниже 0") == [0]
    assert ids("итоги $ не больше −1,75") == [0]
    assert ids("Итоги ₽ не меньше −1.75") == list(range(5))
    assert ids("Итоги € ровно 1,12") == [2, 3]
    assert ids("Итоги ₽ выше 1,12") == [4]
    assert ids("Итоги ₽ наибольшие 2") == []
    assert ids("Итоги ₽ наименьшие 3") == []
    assert ids("Итоги ₽ наименьшие 4") == [0, 1, 2, 3]
    assert ids("Итоги € наибольшие 6") == []
    assert ids("Итоги ₽ не меньше 1 100,00") == []
    for invalid in [
        "итоги 1",
        "итоги % больше 10",
        "Итоги ₽ больше -0,001",
        "итоги ₽ меньше 1 23",
        "Итоги ₽ наименьшие 0",
        "итоги шт. наибольшие 11",
        "Итоги ₽ ниже 1 и выше 2",
        "итоги шт выше 1,50",
        "итоги ₽ выше 10 000 000 000 000",
        "итоги ₽ максимум 3",
    ]:
        assert parse(invalid) is None, invalid


def test_selection_includes_exact_number_and_negatives_for_independent_verification(
    model,
):
    source = [("Заказы ₽", "30,00"), ("Налог ₽", "1 000,00"), ("Аванс ₽", "750,00")]
    for seq in [source, source[::-1], source[1:] + source[:1]]:
        frame = example(seq)
        result = model.choose(frame, "Итоги ₽ наибольшие 2")
        assert result["reason"] == "amount_ok", result
        assert len(result["hits"]) == 3
        for item in result["hits"]:
            label, expected = seq[(item["y"] - 10) // 50]
            assert item["selected"] == (label != "Заказы ₽")
            assert item["value"] == int(expected.split(",")[0].replace(" ", "")) * 100
            assert item["unit"] == "₽"
    frame = example([*source[:2], ("Аванс ₽", "")])
    assert not choose(model, frame, "Итоги ₽ наибольшие 1")["hits"]


def test_cancel_if_multiscale_totals_disagree():
    class Inconsistent:
        @staticmethod
        def _read(_, boxes, cancel, *, height):
            return [("2,90" if height == 22 else "2,80", 1.0)] * len(boxes)

    page = np.zeros((20, 200, 3), np.uint8)
    page[5:15, 4:32, 1] = 255
    assert not read_totals(Inconsistent(), page, [(1, 2, 38, 18)])
    assert not read_totals(Inconsistent(), page, [None])
    assert not read_totals(Inconsistent(), page, [(1, 2, 38, 18)] * 41)


def test_value_sign_zero_and_exact_tie(model):
    src = [
        ("Аванс ₽", "-1 234,56"),
        ("Налог ₽", "-9,00"),
        ("План ₽", "0,00"),
        ("Скидки ₽", "-9,00"),
        ("Заказы ₽", "14,00"),
    ]
    frame = example(src)
    result = model.choose(frame, "Итоги ₽ ровно -9")
    assert [item["value"] for item in result["hits"]] == [-123456, -900, 0, -900, 1400]
    assert [item["selected"] for item in result["hits"]] == [
        False,
        True,
        False,
        True,
        False,
    ]
    assert not choose(model, frame, "Итоги ₽ наименьшие 2")["hits"]
    assert not choose(model, frame, "Итоги € меньше 0")["hits"]
    assert not choose(model, example([("Заказы р", "7,00")]), "Итоги ₽ больше 0")[
        "hits"
    ]
    assert not choose(model, example([*src, ("Заказы €", "8,00")]), "Итоги ₽ меньше 0")[
        "hits"
    ]


def test_units_include_all_rows_even_if_fractional_parts_cancel():
    def check(name, values):
        rows = [[v] for v in values]
        return check_column(rows, None, 0, name)[0]["amount_unit"]

    assert check("Планы шт", ["2", "17"]) == "шт"
    assert check("Планы, шт.", ["0", "(5)"]) == "шт"
    assert check("Траты ₽", ["0", "(5 руб.)", "3 RUB", "8 ₽"]) == "₽"
    assert check("Планы шт", ["5,5", "4,5"]) == ""
    assert check("Планы шт", ["5", "4 RUB"]) == ""
    assert check("Планы $", ["5", "(4 руб.)"]) == ""
    assert check("Планы €", ["5", "4 ₽"]) == ""
    assert check("Планы €", ["5", ""]) == ""
    for label in (
        "Заказы руб. €",
        "Цены % ₽",
        "План шт $",
        "Сумма € ₽",
        "Цена",
        "План USD шт",
    ):
        assert check(label, ["0", "1"]) == ""


def test_whole_number_requires_distinct_column_and_valid_input(model):
    canvas = Image.new("L", (450, 150), 249)
    draw = ImageDraw.Draw(canvas)
    face = ImageFont.truetype("assets/fonts/NotoSans-Regular.ttf", 16)
    rows = []
    for j, n in enumerate(("1196", "624", "текст")):
        y = 25 + j * 50
        rows.append(Caption(20, y, "Аванс", 0.99, bounds=(13, y - 7, 27, y + 7)))
        draw.text((35, y), "Аванс", font=face, fill=5, anchor="lm")
        draw.text((350, y), n, font=face, fill=5, anchor="lm")
    gray = np.asarray(canvas)
    boxes = [bounds(gray, r) for r in rows]
    a, b, c = read(model.address.ocr.net, gray, boxes)
    assert a and a.text == "1196"
    assert b and b.text == "624"
    assert c is None
    assert not bounds(gray[:, :110], rows[0])
    assert read(None, gray, [None]) == [None]
    assert read(None, gray, [None] * 41) == []


@pytest.mark.parametrize("n", [-8888, -8428, -469, -1, 0, 111190])
def test_signed_compact_quantity_and_full_decision(model, n):
    frame = example([("Заказы шт", "6"), ("Планы шт", str(n)), ("Остатки шт", "4")])
    r = model.choose(frame, "Итоги шт наименьшие 1")
    assert r["reason"] == "amount_ok"
    assert [h["value"] for h in r["hits"]] == [600, n * 100, 400]
    assert [h["selected"] for h in r["hits"]] == [False, n < 4, n > 4]
    assert all(h["unit"] == "шт" for h in r["hits"])


@pytest.mark.parametrize("invalid", ["8,50", "8.04", "5 000", ""])
def test_compact_quantity_abstains_even_if_invalid_row_not_wanted(model, invalid):
    frame = example([("Заказы шт", "6"), ("Планы шт", invalid), ("Остатки шт", "-4")])
    assert not model.choose(frame, "Итоги шт ниже 0")["hits"]
