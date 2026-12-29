"""Сверка выбранных копий. Все документы генерируются тестом в памяти."""

import base64
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from decimal import Decimal

import pytest

from integrations.office.totals import LIMIT, cents, inspect, money, process
from shira.deskwork.office import Formula, read_book, workbook

SOURCE = (
    "Партия;Сумма;Возвраты\n001;1\u202f204,44 ₽;12\n002;(30,50);8\nИтого;1 173,93;\n"
)


SAMPLE = SOURCE.encode()


def request(data=SAMPLE, selected=(), kind="csv", sheet=0, encoding="auto"):
    return {
        "data": base64.b64encode(data).decode(),
        "encoding": encoding,
        "kind": kind,
        "selected": list(selected),
        "sheet": sheet,
    }


def output(result):
    blob = base64.b64decode(result["output"], validate=True)
    assert hashlib.sha256(blob).hexdigest() == result["output_sha256"]
    return read_book(blob)


@pytest.mark.parametrize(
    "arg,answer",
    [
        ("1 004,89", 100489),
        ("−3200.5", -320050),
        ("(2 350,70)", -235070),
        ("-24 руб.", -2400),
        ("9\u00a0876,00 ₽", 987600),
        ("1,000", None),
        ("1,234.56", None),
        ("0", 0),
        ("--1", None),
        ("(-20)", None),
        ("12%", None),
        ("1e4", None),
        ("3,333", None),
        (Decimal("0.0001"), None),
        ("=5+6", None),
        (False, None),
        ("5 USD", None),
    ],
)
def test_russian_units_are_exact(arg, answer):
    assert cents(arg) == answer


def test_reconcile_selected_values_and_keep_original_text():
    analysis = inspect(request())
    assert analysis["codec"] == "CSV · UTF-8 · точка с запятой"
    assert "output" not in analysis and "output_sha256" not in analysis
    assert analysis["sha256"] == hashlib.sha256(SOURCE.encode()).hexdigest()
    assert analysis["sample"] == [
        ["001", "1\u202f204,44 ₽", "12"],
        ["002", "(30,50)", "8"],
    ]
    assert [c["state"] for c in analysis["columns"]] == ["Расхождение", "Нет итога"]
    assert analysis["columns"][0]["delta"] == "0,01"
    assert money(-1) == "−0,01"
    reply = inspect(request(selected=[1]))
    assert reply["columns"] == analysis["columns"]
    changed = output(reply)
    assert changed["Данные"][1] == ["001", Decimal("1204.44"), "12"]
    assert changed["Данные"][-1] == ["Итого", Decimal("1173.94"), None]
    assert changed["Сверка"][1][2:5] == [
        Decimal("1173.93"),
        Decimal("1173.94"),
        Decimal("0.01"),
    ]


@pytest.mark.parametrize(
    "sep,encoding", [(",", "utf-8-sig"), ("\t", "utf-16"), (";", "cp1251")]
)
def test_encoding_and_separator(sep, encoding):
    body = f'Группа{sep}Число\n"Север{sep}А"{sep}"3,50"\nЮг{sep}1\n'
    data = body.encode(encoding)
    req = request(data, [1], encoding="cp1251" if encoding == "cp1251" else "auto")
    out = output(inspect(req))
    assert out["Данные"][1][0] == f"Север{sep}А"
    assert out["Данные"][-1] == ["Итого", Decimal("4.50")]


def test_blank_or_bad_numbers_are_never_zero():
    data = "Код;План;Факт\nА;2;\nБ;2;?\nВ;3;7\nИтого;7;7\n".encode()
    r = inspect(request(data))
    assert r["columns"][1]["examples"] == [2, 3]
    assert r["columns"][1]["total"] == ""
    assert process(json.dumps(request(data, [2])))["ok"] is False
    assert output(inspect(request(data, [1])))["Данные"][1][2] is None


def test_sum_without_footer_or_label_column_stays_in_audit():
    d = output(inspect(request("Март;Апрель\n2;3\n4;4\n".encode(), [0, 1])))
    assert len(d["Данные"]) == 3
    assert d["Сверка"][1][3] == 6 and d["Сверка"][2][3] == 7


def test_csv_looks_like_formula_but_becomes_plain_text():
    d = 'Проект;Кол-во\n"=2+7";12\n"@CALL";8\n'.encode()
    out = output(inspect(request(d, [1])))
    assert out["Данные"][1][0] == "=2+7" and out["Данные"][2][0] == "@CALL"


def test_sheet_selection_and_formula_cache():
    book = workbook(
        {
            "Справка": [["Описание", "Счёт"], ["Прочее", 9]],
            "Отчёт": [
                ["Ответственный", "Рубли"],
                ["Юля", 105],
                ["Ян", 20],
                ["Итого", Formula("SUM(B2:B3)", Decimal("99.98"))],
            ],
        }
    )
    validated = inspect(request(book, [1], "xlsx", sheet=1))
    assert validated["sheets"] == ["Справка", "Отчёт"]
    assert validated["columns"][0]["delta"] == "25,02"
    assert output(validated)["Данные"][-1][1] == 125
    assert not process(json.dumps(request(book, [1], "xlsx", sheet=9)))["ok"]


def test_reject_non_total_formula_and_links():
    rows = [
        ["Товар", "Цена"],
        ["Кофе", 8],
        ["Итого", Formula("SUM(B2:B4)", Decimal(8))],
    ]
    src = workbook({"Лист": rows})
    assert not process(json.dumps(request(src, [1], "xlsx")))["ok"]
    for name, body in [
        ("xl/vbaProject.bin", b"0"),
        (
            "xl/worksheets/_rels/sheet1.xml.rels",
            b'<Relationships><Relationship TargetMode="External"/></Relationships>',
        ),
        ("xl/externalLinks/foo.xml", b"<x/>"),
    ]:
        buf = io.BytesIO(workbook({"Лист": rows[:-1]}))
        with zipfile.ZipFile(buf, "a") as z:
            z.writestr(name, body)
        assert not process(json.dumps(request(buf.getvalue(), [1], "xlsx")))["ok"]


@pytest.mark.parametrize(
    "rows",
    [
        "a;a\nb;1\n",
        "a;b\nx;1\nИтого;1\nz;2\n",
        "X;Y\n1\n",
        "a;b\nИтого;5\n",
        "a;b\nn;no\n",
        "a;\n1;2",
        "a;b\n\u202e;1",
    ],
)
def test_bad_tables_stop(rows):
    answer = process(json.dumps(request(rows.encode(), [1])))
    assert answer["ok"] is False and set(answer) == {"ok", "error"}


def test_limits_and_no_implicit_filename():
    for r in [
        request(b"0" * (LIMIT + 1)),
        request(selected=[1, 1]),
        request(selected=[True]),
        request(selected=[-1]),
        request(selected=[0]),
        request() | {"path": "C:/sample.csv"},
    ]:
        assert not process(json.dumps(r))["ok"]
    assert process(b"not json")["ok"] is False


def test_standard_library_process_round_trip():
    line = json.dumps(request(selected=[1, 2])).encode() + b"\n"
    reply = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "integrations.office.totals"],
        input=line,
        capture_output=True,
        check=True,
        timeout=20,
    )
    assert reply.stderr == b"" and reply.stdout.count(b"\n") == 1
    assert output(json.loads(reply.stdout))["Данные"][-1] == [
        "Итого",
        Decimal("1173.94"),
        20,
    ]


def test_ambiguous_decimal_csv_requires_explicit_separator():
    body = "Бригада;Заказов;Сумма, ₽\nСевер;4;21 231,30\nЮг;3;15 103,90\nИтого;7;36 340,20\n"
    job = request(body.encode())
    failure = process(json.dumps(job))
    assert not failure["ok"] and "несколько разделителей" in failure["error"]
    result = inspect(job | {"separator": ";", "selected": [1, 2]})
    assert result["columns"][1]["delta"] == "−5,00"
    assert output(result)["Данные"][-1] == ["Итого", 7, Decimal("36335.20")]
    for sep in ["+", "123", [], None]:
        assert not process(json.dumps(job | {"separator": sep}))["ok"]


def test_first_sheet_of_text_does_not_hide_the_table():
    body = workbook(
        {
            "Читай": [["Раздел", "Как читать"], ["Суммы", "Указаны в рублях"]],
            "Объём": [["Сектор", "Доход"], ["Юг", 7]],
        }
    )
    job = request(body, kind="xlsx")
    reply = process(json.dumps(job))
    assert not reply["ok"] and reply["sheets"] == ["Читай", "Объём"]
    assert output(inspect(job | {"sheet": 1, "selected": [1]}))["Данные"][-1] == [
        "Итого",
        7,
    ]
    assert "sheets" not in process(json.dumps(job | {"selected": [1]}))


def rewrite_xlsx(raw, replace):
    buf = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(raw)) as z,
        zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as out,
    ):
        for f in z.infolist():
            part = z.read(f)
            if f.filename in replace:
                old, new = replace[f.filename]
                assert old in part
                part = part.replace(old, new)
            out.writestr(f.filename, part)
    return buf.getvalue()


def test_summary_omits_data_rows_names_and_properties():
    raw = workbook(
        {
            "ЛИЧНОЕ": [
                ["Имена", "Идентификаторы", "Сумма"],
                ["Алиса", "70098", Decimal("7.10")],
                ["Влад", "70090", Decimal("3.00")],
                ["Итого", None, Decimal("10.11")],
            ],
            "Другие": [["Пример", "Код"], ["Чужая строка", "Y57"]],
        }
    )
    data = io.BytesIO(raw)
    with zipfile.ZipFile(data, "a") as z:
        z.writestr("docProps/core.xml", b"<creator>Unrelated author</creator>")
    req = request(data.getvalue(), [2], "xlsx")
    answer = inspect(req | {"audit": True})
    blob = base64.b64decode(answer["audit"], validate=True)
    assert hashlib.sha256(blob).hexdigest() == answer["audit_sha256"]
    assert len(blob) < 65536
    stripped = read_book(blob)
    assert list(stripped) == ["Сверка"]
    assert stripped["Сверка"][1] == [
        "Сумма",
        "Расхождение",
        Decimal("10.11"),
        Decimal("10.10"),
        Decimal("-0.01"),
        2,
    ]
    full = output(answer)
    assert list(full) == ["Данные", "Сверка"]
    assert full["Данные"][1][:2] == ["Алиса", "70098"]
    for raw in [blob, base64.b64decode(answer["output"])]:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert all(f.date_time == (2020, 1, 1, 0, 0, 0) for f in z.infolist())
            assert not z.comment and all(not f.extra for f in z.infolist())
            xml = b"".join(z.read(name) for name in z.namelist()).decode()
            assert all(not name.startswith("docProps/") for name in z.namelist())
            private = ["ЛИЧНОЕ", "Чужая строка", "Unrelated author"]
            if raw == blob:
                private += ["Имена", "Идентификаторы", "Алиса", "Влад", "70098"]
            assert all(v not in xml for v in private)
    assert "audit" not in inspect(req)
    assert "audit" not in inspect(req | {"selected": [], "audit": True})
    assert process(json.dumps(req | {"audit": 1}))["ok"] is False


def test_decimal_binary_representations_and_fractional_kopeks():
    raw = workbook({"Лист": [["Зона", "Сумма"], ["Юг", Decimal("661.07")]]})

    def check(value):
        source = rewrite_xlsx(raw, {"xl/worksheets/sheet1.xml": (b"661.07", value)})
        return process(json.dumps(request(source, [1], "xlsx")))

    assert output(check(b"661.0700000000001"))["Данные"][-1][1] == Decimal("661.07")
    for v in [b"661.0699999999999", b"661.074", b"661.075", b"661.071000001"]:
        assert not check(v)["ok"]
    for change in [
        {"xl/workbook.xml": (b"<bookViews>", b'<workbookPr date1904="1"/><bookViews>')},
        {"xl/styles.xml": (b'numFmtId="164"', b'numFmtId="10"')},
        {"xl/styles.xml": (b'numFmtId="164"', b'numFmtId="21"')},
        {"xl/worksheets/sheet1.xml": (b'<col min="1"', b'<col hidden="1" min="1"')},
    ]:
        assert not process(json.dumps(request(rewrite_xlsx(raw, change), [1], "xlsx")))[
            "ok"
        ]


def test_filtered_audit_has_only_real_differences_and_no_source_labels():
    source = (
        "Имя;Платёж;Код;Подтверждение;Масса;Выплаты\n"
        "Подрядчик;10;91;8;3;5\n"
        "Итого;11;91;нет;;7\n"
    ).encode()
    base = request(source, [1, 2, 3, 4, 5]) | {"audit": True}
    ordinary = inspect(base)
    answer = inspect(base | {"differences": True})
    assert ordinary["output"] == answer["output"]
    assert ordinary["audit_columns"] == [1, 2, 3, 4, 5]
    assert answer["audit_columns"] == [1, 5]
    blob = base64.b64decode(answer["audit"], validate=True)
    assert hashlib.sha256(blob).hexdigest() == answer["audit_sha256"]
    rows = read_book(blob)["Сверка"]
    assert [r[0] for r in rows[1:]] == ["Платёж", "Выплаты"]
    assert [r[4] for r in rows[1:]] == [-1, -2]
    with zipfile.ZipFile(io.BytesIO(blob)) as zip_file:
        xml = b"".join(zip_file.read(name) for name in zip_file.namelist()).decode()
        for hidden in ["Код", "Масса", "Имя", "Подрядчик", "Подтверждение", "Совпало"]:
            assert hidden not in xml
    # Ни отсутствие расхождений, ни пустой предыдущий итог не означают
    # разрешение вернуть полную таблицу.
    empty = inspect(base | {"selected": [2, 3, 4], "differences": True})
    assert empty["audit_columns"] == []
    assert len(read_book(base64.b64decode(empty["audit"]))["Сверка"]) == 1
    for job in (
        {"differences": 1},
        {"differences": True, "audit": False},
        {"differences": True, "selected": []},
    ):
        assert process(json.dumps(base | job))["ok"] is False
