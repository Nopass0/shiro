"""Дубли, похожие подписи, двоеточие и цифры внутри одной строки."""

from __future__ import annotations

from decimal import Decimal

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from bench.office_receipt.invoice_forms import form
from integrations.office.receipt_scan import (
    Reader,
    components,
    divide,
    in_line,
    spelled_amount,
)


def page(*lines, face=None, size=26):
    im = Image.new("RGB", (980, 124 + len(lines) * 56), "white")
    d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype(face or "assets/fonts/NotoSans-Regular.ttf", size)
    except OSError:
        pytest.skip("В этой ОС нет шрифта примера")
    for i, line in enumerate(lines):
        d.text((40, 48 + 56 * i), line, font=f, fill="#141F29")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


@pytest.fixture(scope="module")
def reader():
    return Reader()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1 250,07 EUR", (125007, "€")),
        ("−2,01 usd.", (-201, "$")),
        ("0.20\u202fRUB", (20, "₽")),
        ("13,00 RUB EUR", None),
        ("75.50RUB", None),
        ("0,00 CNY", None),
        ("02,04 USD", None),
        ("1 0,10 USD", None),
        ("9,0 EUR", None),
        ("9,001 EUR", None),
        ("9,,00 EUR", None),
        ("−−90,00 RUB", None),
    ],
)
def test_spelling_requires_separate_currency_and_two_votes(raw, expected):
    assert spelled_amount([(raw, 0.99)]) is None
    assert spelled_amount([(raw, 0.96), (raw, 0.98)]) == expected
    assert spelled_amount([(raw, 0.96), (raw, 0.98), ("4,23 GBP", 0.9)]) is None


def test_no_preference_when_iso_decoders_disagree():
    pair = [("1,00 USD", 0.96), ("1,00 usd.", 0.98)]
    assert spelled_amount(pair + [("1,00 EUR", 0.78)]) is None
    assert spelled_amount(pair + [("−1,00 USD", 0.81)]) is None


def test_attached_example_has_no_network_shortcut():
    from bench.office_receipt.invoice_client import bill, inputs
    from integrations.office.envelope import attachment, picture
    from integrations.office.receipt import decode

    reader = Reader()
    raw = b"item;amount\nA;100\n"
    data = inputs(raw)["Восток.eml"]
    assert attachment(data, pictures=[]) == ("csv", raw)
    image = picture(data)
    assert image == bill()
    for query, n in [("Итого", 75051), ("К оплате", 75050), ("Скидка", 1)]:
        got, _, where = reader.observation(decode(image), query)
        assert got.amount == n and got.unit == "₽" and where is not None


def test_inline_geometry_requires_two_dots_and_keeps_suffix():
    title = "Итого к оплате"
    image = page(title + ": 12 304,45 руб.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    whole = components(gray)
    assert len(whole) == 1
    parts, links = divide(gray, whole)
    assert len(parts) == 2 and links[parts[0]] == parts[1]
    assert parts[1][-2] == whole[0][-2]
    for token in ("", ".", ";", " –", " •", "  "):
        grey = cv2.cvtColor(page(title + token + " 12 304,45 руб."), cv2.COLOR_BGR2GRAY)
        assert all(in_line(grey, b) is None for b in components(grey))


def test_label_is_not_an_action(reader):
    x = page(
        "Сумма без НДС: 14 100,00 руб.",
        "НДС: 2 820,00 руб.",
        "Итого к оплате: 16 920,00 руб.",
    )
    result, _, where = reader.observation(x, "Итого к оплате")
    assert result.amount == 1692000 and result.unit == "₽" and where is not None
    assert where[1] > 140
    assert reader.observation(x, "К оплате")[0].amount is None
    assert reader.observation(x, "Итого")[0].amount is None


@pytest.mark.parametrize(
    "rows",
    [
        ("Итого к оплате: 12 345,67 руб.", "Итого к оплате: 12 345,67 руб."),
        ("Итого к оплате: 12 345,67 руб.", "Итого к оплате: 12 345,68 руб."),
        ("Итого к оплате: 12 345,67 руб.", "Итого к оплате            12 345,67 руб."),
        ("Итого к оплате: 58,00 руб.  55,00 руб.",),
        ("Итого к оплате: —",),
        ("Итого к оплате: 58,0 руб.",),
        ("Итого к оплате 58,01 руб.",),
        ("Итого без НДС: 12 345,67 руб.",),
        ("Дата отгрузки: 12.12.23",),
    ],
)
def test_refuse_more_than_one_possible_answer(reader, rows):
    assert reader.observation(page(*rows), "Итого к оплате")[0].amount is None


def test_new_invoices_do_not_accept_document_or_markup():
    row = {
        "text": "Учебный счёт\nСтрока\n<script>eval</script>\nИтого: 8 207,99 руб.\nСпасибо\nТест",
        "currency": "RUB",
        "expected": {"total_amount": Decimal("8207.99")},
    }
    design = form(row, 0, "ledger", "revised")
    assert design.value == 820800 and design.printed == "8 208,00 руб."
    assert "<script>" not in design.page and "&lt;script&gt;" in design.page
    with pytest.raises(ValueError, match="расходится"):
        form({**row, "expected": {"total_amount": Decimal("8208.00")}}, 0)
    with pytest.raises(ValueError):
        form(row, 0, "../forms")


def test_row_picker_uses_parallel_strips_with_no_text_amounts():
    import base64
    import json
    from pathlib import Path

    from integrations.office.receipt import process, verify

    raw = Path("bench/fixtures/office/statement.png").read_bytes()
    request = {"image": base64.b64encode(raw).decode(), "mode": "amount-rows"}
    for extra in ("query", "expected", "path", "code", "target", "selected"):
        assert process(json.dumps({**request, extra: "К оплате"}).encode()) == {
            "error": "invalid"
        }
    answer = process(json.dumps(request).encode())
    assert set(answer) == {"rows", "source"}
    rows = answer["rows"]
    assert [r["label"] for r in rows][1:] == ["Услуги", "Итого", "Скидка", "К оплате"]
    assert all(set(row) == {"label", "crop"} for row in rows)
    assert sum(len(r["crop"]) for r in rows) <= 720_000
    for item, expected in ((rows[2], 75051), (rows[-1], 75050)):
        proof = verify(raw, "image", item["label"])
        assert proof["source"] == answer["source"] and proof["cents"] == expected
        assert item["crop"] == proof["crop"]


def test_row_picker_never_offers_duplicates_or_conflicting_units(reader):
    from integrations.office.receipt import LABEL, preview
    from integrations.office.receipt_invoice import rows

    for lines in [
        ("К оплате: 750,50 RUB", "К оплате: 750,51 RUB"),
        ("К оплате: 110,50 EUR", "К оплате: 110,50 EUR"),
        ("К оплате: 110,50 CNY",),
        ("К оплате: 110,50 RUB EUR",),
        ("К оплате: 110,500 USD",),
        ("К оплате: 110,50 USD       110,50 USD",),
    ]:
        assert rows(reader, page(*lines), LABEL, preview) == []
