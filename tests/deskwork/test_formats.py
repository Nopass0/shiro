from __future__ import annotations

import io
from datetime import date
from decimal import Decimal
from zipfile import ZipFile

import pytest

from shira.deskwork.formats import csv_bytes, csv_rows, parse_date, price, read_page
from shira.deskwork.office import Formula, document, read_book, read_document, workbook


@pytest.mark.parametrize(
    "value,hint,expected",
    [
        ("1\u00a0235,40 ₽", "RUB", (123540, "RUB")),
        ("15\u202f042.6 руб.", "", (1504260, "RUB")),
        ("$ 3.70", "USD", (370, "USD")),
        ("15,01 €", "—", (1501, "EUR")),
        ("RUB 0", "", (0, "RUB")),
        ("1 000", "EUR", (100000, "EUR")),
        (Decimal("99.02"), "USD", (9902, "USD")),
    ],
)
def test_price_formats(value, hint, expected):
    assert price(value, hint) == expected


@pytest.mark.parametrize(
    "value,hint",
    [
        ("$ 0,10", ""),
        ("1,20 $", "CAD"),
        ("€ 10", "USD"),
        ("6,000", "RUB"),
        ("12 34,50", "RUB"),
        ("1,000.35", "USD"),
        ("1.23 € $", "EUR"),
        ("по запросу", ""),
        ("−25", "RUB"),
        ("1.000,0", "EUR"),
        (Decimal("0.001"), "EUR"),
        (Decimal("NaN"), "USD"),
    ],
)
def test_uncertain_currency_or_fraction_is_never_guessed(value, hint):
    with pytest.raises(ValueError):
        price(value, hint)


def test_calendar_dates_and_table_fields():
    assert parse_date("02/03/2025") == date(2025, 3, 2)
    assert parse_date("29.02.2024") == parse_date("2024-02-29")
    for value in ("29.02.2025", "04/11/25", "1.2/2024", "2025-04-63"):
        with pytest.raises(ValueError):
            parse_date(value)
    rows = [
        ["Операция", "Сумма", "Текст"],
        ["001", "1 210,05", 'Филиал "Три"; вход\nЗнак + или -'],
        ["002", "0", ""],
    ]
    for sep, encoding in ((";", "utf-8-sig"), (",", "utf8"), ("\t", "cp1251")):
        assert csv_rows(csv_bytes(rows, sep, encoding)) == rows


def test_ooxml_roundtrips_only_safe_content_and_never_evaluates_formulas():
    a = Formula("SUM(B2:B2)", Decimal("5.00"))
    table = [
        ["Операция", "Сумма", "Дата", "Комментарий"],
        ["010", Decimal("5.00"), date(2025, 1, 2), "=3+7\n& <данные>"],
        ["Итого", a, None, None],
    ]
    package = workbook({"Работа": table})
    assert read_book(package) == {"Работа": table}
    assert package == workbook({"Работа": table})
    with pytest.raises(ValueError):
        workbook({"Ошибка": [["Итог"], [Formula("1+1", Decimal("2.00"))]]})
    memo = document("Отчёт", ["Разные\nстроки"], [("Данные", [["Текст"], ["А & Б"]])])
    assert read_document(memo) == (
        ["Отчёт", "Разные\nстроки", "Данные"],
        [[["Текст"], ["А & Б"]]],
    )


def test_unsupported_archive_parts_and_dynamic_html_are_rejected():
    data = workbook({"A": [["Безопасный текст"]]})
    for member, content in (
        ("../outside.xml", b"x"),
        ("xl/vbaProject.bin", b"x"),
        ("extra.rels", b"<!DOCTYPE x><x/>"),
        (
            "xl/extra.rels",
            b'<Relationships><Relationship TargetMode="External" Target="file:///out"/></Relationships>',
        ),
    ):
        buf = io.BytesIO(data)
        with ZipFile(buf, "a") as z:
            z.writestr(member, content)
        with pytest.raises(ValueError):
            read_book(buf.getvalue())
    with pytest.raises(ValueError):
        read_page(b"<h1>Page</h1><script>bad()</script>")
