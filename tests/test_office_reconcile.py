"""Сопоставление по коду двух вымышленных выгрузок. Файлы в памяти."""

import base64
import hashlib
import io
import json
import random
import subprocess
import sys
import zipfile
from decimal import Decimal as D
from pathlib import Path

import pytest

from integrations.office.reconcile import LIMIT, MAX_WIRE, STATES, process, quantity
from shira.deskwork.office import Formula, read_book, workbook


def item(rows, sheet=0, kind="csv", encoding="auto", separator="auto"):
    if isinstance(rows, str):
        rows = rows.encode()
    if isinstance(rows, (list, dict)):
        rows = workbook({"Данные": rows} if isinstance(rows, list) else rows)
        kind = "xlsx"
    return {
        "kind": kind,
        "data": base64.b64encode(rows).decode(),
        "encoding": encoding,
        "separator": separator,
        "sheet": sheet,
    }


def request(a, b=None, mapping=None, confirm=False):
    data = {"mapping": None, "files": [a], "confirm_unit": confirm}
    if b is not None:
        data["files"].append(b)
        data["mapping"] = [[0, 1], [0, 1]] if mapping is None else mapping
    return json.dumps(data, ensure_ascii=False).encode()


def view(*args, **kwargs):
    msg = process(request(*args, **kwargs))
    assert msg["ok"], msg
    return msg


def rejected(*args, **kwargs):
    msg = process(request(*args, **kwargs))
    assert msg["ok"] is False and msg["error"] and "comparison" not in msg
    return msg["error"]


def blob(data):
    raw = base64.b64decode(data["data"], validate=True)
    assert hashlib.sha256(raw).hexdigest() == data["sha256"]
    return raw


def test_independent_columns_right_order_and_equal_totals():
    a = item("Номер;Сумма ₽\nX;1 000,50\nY;(45,50)\nZ;0\nИтого;954,99\n")
    b = item(
        [
            ["Сумма, руб.", "Инфо", "Код"],
            [0, "Скрытый комментарий", "Z"],
            [D("-44.50"), "", "Y"],
            [D("999.50"), "", "X"],
            [Formula("SUM(A2:A4)", D("955.00")), "Итого", ""],
        ]
    )
    result = view(a, b, [[0, 1], [2, 0]])
    first, second = result["files"]
    assert (first["suggest_key"], first["suggest_value"]) == (0, 1)
    assert (second["suggest_key"], second["suggest_value"]) == (2, 0)
    comp = result["comparison"]
    assert comp["unit"] == "₽" and not comp["unit_confirmed"]
    assert comp["totals"] == [95500, 95500, 0] and comp["prior"] == [95499, 95500]
    assert comp["review"] == 3 and comp["counts"] == [1, 2, 0, 0, 0, 0, 0]
    pages = read_book(blob(comp["output"]))
    data = pages["Сверка"][1:]
    assert data == [
        ["X", STATES[1], 2, 4, D("1000.50"), D("999.50"), -1],
        ["Y", STATES[1], 3, 3, D("-45.50"), D("-44.50"), 1],
        ["Z", STATES[0], 4, 2, 0, 0, 0],
    ]
    assert "Скрытый комментарий" not in str(pages)
    assert read_book(blob(comp["audit"])) == {
        "Сверка": [
            ["Что проверить", "Число записей"],
            [STATES[1], 2],
            ["Итог первой", 1],
        ]
    }


def test_ambiguous_keys_and_missing_quantities_each_source_row_once():
    left = item("Код;Количество шт.\n001;4\nX;2\nX;3\n;5\nz;\nA;5\n")
    right = item([["ID", "Остаток, шт."], [1, 5], ["X", 8], ["z", 2], ["a", 5]])
    comp = view(left, right)["comparison"]
    assert comp["counts"] == [0, 0, 2, 2, 3, 1, 1]
    assert comp["review"] == 9
    assert comp["totals"] == [None, 2000, None]
    rows = read_book(blob(comp["output"]))["Сверка"][1:]
    for j, n in [(2, 6), (3, 4)]:
        assert sorted(row[j] for row in rows if row[j]) == list(range(2, 2 + n))
    assert all(r[-1] is None for r in rows)
    assert (
        len([r for r in rows if r[0] == "X" and (r[2] is None) != (r[3] is None)]) == 3
    )


def test_multiple_worksheets_and_manual_confirmation():
    book = {
        "Обложка": [["Ежедневная выгрузка"]],
        "Данные": [["Артикул", "Сумма"], ["001", 4]],
    }
    assert process(request(item(book)))["sheets"] == list(book)
    first = item(book, sheet=1)
    second = item("Код;Сумма\n001;4,00 ₽\n")
    assert "единицах" in rejected(first, second)
    comp = view(first, second, confirm=True)["comparison"]
    assert comp["unit"] == "₽" and comp["unit_confirmed"]
    assert comp["review"] == 0 and comp["audit"] is None
    assert comp["totals"] == [400, 400, 0]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1 245,36 ₽", (124536, "₽")),
        ("(765.12 руб.)", (-76512, "₽")),
        ("−7,16 кг", (-716, "кг")),
        ("10 шт.", (1000, "шт")),
        ("12USD", (1200, "$")),
        ("−5 л", (-500, "л")),
        ("3 ч", (300, "ч")),
        ("2 €", (200, "€")),
        ("-0,01", (-1, "")),
        ("", (None, "")),
        (None, (None, "")),
    ],
)
def test_exact_hundredths(value, expected):
    assert quantity(value) == expected


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Сумма, ₽\nA;1", "Сумма, $\nA;1"),
        ("Сумма, ₽\nA;1 euro", "Сумма, ₽\nA;1"),
        ("Сумма, ₽\nA;1 €", "Сумма, ₽\nA;1"),
        ("Сумма, ₽\nA;1 ₽ €", "Сумма, ₽\nA;1"),
        ("Сумма, тыс. ₽\nA;1", "Сумма, ₽\nA;1000"),
        ("Цена, руб./кг\nA;1", "Сумма, ₽\nA;1"),
        ("Кол-во, шт\nA;1,5", "Кол-во, шт\nA;1"),
        ("Количество\nA;1", "Кол-во, шт\nA;1,2"),
        ("Сумма, ₽\nA;1\nИтого;2 €", "Сумма, ₽\nA;1"),
        ("Процент, %\nA;10", "Выполнение\nA;10"),
        ("Количество\nA;1\nИтого;3,2", "Кол-во, шт\nA;1"),
        ("Значение\nA;1,2", "Кол-во, шт\nA;1"),
        ("Сумма, ₽\nA;1\nB;5000 USD", "Сумма, ₽\nA;1"),
    ],
)
def test_ambiguous_units_rejected_even_if_manually_confirmed(a, b):
    rejected(item("Код;" + a + "\n"), item("Код;" + b + "\n"), confirm=True)


def test_fields_and_size_limits():
    ok = item("Код;Сумма ₽\nA;1\n")
    for bad in [
        [[0, 0], [0, 1]],
        [[0, 1], [0, 2]],
        [[True, 0], [0, 1]],
        [[-1, 0], [0, 1]],
        [0, 1],
    ]:
        rejected(ok, ok, bad)
    for key in [" A", "A ", "x" * 121, "_x0041_", '"a\nb"', '"a\tb"']:
        rejected(item("Код;Сумма ₽\n" + key + ";1\n"), ok)
    rejected(item("Код;Сумма ₽\nA;9 999 999 999 999,99\nB;0,01\n"), ok)
    rejected(item("Код;Сумма ₽\nA;−9 999 999 999 999,99\n"), ok)
    rejected(item([["Код", "Сумма ₽"], [D("1.05"), 1]]), ok)
    rejected(item(b"#" * (LIMIT + 1)))
    assert not process(b" " * (MAX_WIRE + 1))["ok"]
    assert not process(b"{}")["ok"]
    assert not process(b'{"files":[],"mapping":null,"confirm_unit":false}')["ok"]
    assert not process(request({**ok, "path": "disk.csv"}))["ok"]


def test_safe_text_not_formula_and_zero_padded_keys():
    a = item("Код;Оплата, ₽\n=1+1;7\n+1;2\n0001;10\n1;2\n")
    b = item([["Код", "Сумма ₽"], ["=1+1", 7], ["+1", 2], [1, 2], ["0001", 10]])
    data = view(a, b)["comparison"]
    assert data["counts"] == [4, 0, 0, 0, 0, 0, 0]
    book = blob(data["output"])
    assert [r[0] for r in read_book(book)["Сверка"][1:]] == ["=1+1", "+1", "0001", "1"]
    with zipfile.ZipFile(io.BytesIO(book)) as z:
        assert b"<f>" not in z.read("xl/worksheets/sheet2.xml")


def test_guarded_ooxml_does_not_accept_external_links_or_scaled_cells():
    raw = workbook({"Учёт": [["Номер", "Сумма ₽"], ["A", D("2.45")]]})

    def changed(patch):
        out = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(raw)) as src, zipfile.ZipFile(out, "w") as dest:
            for name in src.namelist():
                dest.writestr(name, patch(name, src.read(name)))
        return item(out.getvalue(), kind="xlsx")

    for fmt in ("00000", "0.00,,", "0.00 USD", "0.00 ₽", "0%"):
        rejected(
            changed(
                lambda name, data, fmt=fmt: data.replace(
                    b"#,##0.00;[Red](#,##0.00);0.00", fmt.encode()
                )
            )
        )
    rejected(
        changed(
            lambda name, data: data.replace(
                b'Target="worksheets/sheet1.xml"',
                b'Target="https://example.invalid/a.xml"',
            )
        )
    )
    rejected(
        changed(
            lambda name, data: data.replace(b'<row r="2"', b'<row hidden="1" r="2"')
        )
    )
    rejected(item([["A", "B"], ["001", Formula("SUM(B1:B1)", D("3.00"))]]))
    rejected(item(b"PK\x03\x04", kind="xlsx"))


def test_local_stdin_and_legacy_csv():
    raw = 'Номер\tПравка\tСумма, руб.\n123\t"А\tВ"\t10,00\n'.encode("cp1251")
    rejected(item(raw))
    encoded = item(raw, encoding="cp1251", separator="\t")
    body = request(encoded)
    run = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-X",
            "utf8",
            "-u",
            "-c",
            "import runpy,sys;sys.path.insert(0,'.');runpy.run_module('integrations.office.reconcile',run_name='__main__')",
        ],
        input=body + b"\n",
        capture_output=True,
        timeout=10,
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    assert not run.stderr
    result = json.loads(run.stdout)
    assert result == view(encoded)
    assert result["files"][0]["sample"] == [["123", "А В", "10,00"]]


def test_full_outer_join_without_row_loss():
    n = 4094
    keys = list(range(2 * n))
    random.Random(60473).shuffle(keys)
    inputs = [
        item("Код;Сумма ₽\n" + "".join(f"{j:05d};{j}\n" for j in part))
        for part in [keys[:n], keys[n:]]
    ]
    data = view(*inputs)["comparison"]
    assert data["counts"] == [0, 0, n, n, 0, 0, 0]
    assert data["review"] == 2 * n
    book = read_book(blob(data["output"]))
    rows = book["Сверка"][1:] + book["Сверка 2"][1:]
    assert len(rows) == 2 * n and len({r[0] for r in rows}) == 2 * n
    assert data["totals"][2] == 100 * (sum(keys[n:]) - sum(keys[:n]))


@pytest.mark.parametrize(
    "label",
    [
        "м2",
        "м²",
        "кв. м",
        "м^3",
        "м ³",
        "см²",
        "см^2",
        "км2",
        "куб. см",
        "м/с",
        "мин/км",
        "дм",
        "мм",
        "мин и ч",
        "мин ₴",
        "мин без учёта кг",
    ],
)
def test_area_volume_and_mixed_measurements_are_never_length(label):
    a = item(f"Код;Длина, {label}\nA;1\n")
    b = item("Код;Длина, м\nA;1\n")
    assert rejected(a, b, confirm=True)


def test_workday_is_not_a_second_unit_of_payment():
    a = item("Код;Плата за день, ₽\nA;50\n")
    b = item("Код;Ставка, руб\nA;50\n")
    assert view(a, b)["comparison"]["unit"] == "₽"
