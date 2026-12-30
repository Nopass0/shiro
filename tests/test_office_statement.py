"""Только искусственные данные. Браузер в модульных тестах не нужен."""

from __future__ import annotations

import json
from base64 import b64decode, b64encode
from decimal import Decimal
from io import BytesIO
from zipfile import ZipFile

import pytest

from bench.office_conditional import PRIVATE, examples
from integrations.office.statement import MAX_DOC, compose, process
from integrations.office.statement_browser import CSP, URL, Closed, Preview, markup
from integrations.office.totals import inspect
from shira.deskwork.office import read_book, read_document, workbook


def encode(value):
    return b64encode(value).decode("ascii")


def packet(case=0, columns=(1,), *, diff=True, csv=None):
    view = inspect(
        {
            "kind": "eml" if csv is None else "csv",
            "encoding": "auto",
            "separator": "auto" if csv is None else ";",
            "sheet": 0,
            "data": encode(
                examples(case)["Восток.eml"] if csv is None else csv.encode()
            ),
            "selected": list(columns),
            "audit": True,
            "differences": diff,
        }
    )
    return {
        "book": view["output"],
        "audit": view["audit"],
        "count": view["row_count"],
        "different": diff,
    }


def test_statement_contains_only_the_checked_difference_in_both_views():
    data = packet(columns=(1, 2))
    result = compose(data)
    docx = b64decode(result["body"])
    page = markup(docx)
    labels = [["Доход, ₽", "950,00", "945,00", "−5,00"]]
    assert result["rows"] == labels
    assert compose(data)["body"] == result["body"]
    assert read_document(docx)[1][0][1:] == labels
    assert len(docx) < MAX_DOC and "−5,00".encode() in page
    with ZipFile(BytesIO(docx)) as z:
        assert set(z.namelist()) == {
            "[Content_Types].xml",
            "_rels/.rels",
            "word/document.xml",
            "word/styles.xml",
            "word/_rels/document.xml.rels",
        }
        content = b"".join(z.read(name) for name in z.namelist()) + page
        for hidden in (
            "Сосна",
            "Озеро",
            "Мост",
            "Восток",
            "Возвраты",
            "Расход",
            PRIVATE,
            "859.23",
            "345,00",
            "0,00 ₽",
            "TargetMode=",
        ):
            assert hidden.encode() not in content


def test_no_differences_means_no_document():
    assert process(json.dumps(packet(1)).encode()) == {"ok": False}
    kept = compose(packet(1, diff=False))
    assert kept["rows"] == [["Доход, ₽", "945,00", "945,00", "0,00"]]


def test_signs_missing_old_and_preserved_order():
    csv = (
        "Отдел;Оплата, ₽;Расход, ₽;Штук\nА;123,30;-42;43\nБ;33,42;-44;11\nИтого;;-85;54"
    )
    result = compose(packet(columns=(3, 2, 1), csv=csv, diff=False))
    assert result["rows"] == [
        ["Штук", "54,00", "54,00", "0,00"],
        ["Расход, ₽", "−85,00", "−86,00", "−1,00"],
        ["Оплата, ₽", "—", "156,72", "—"],
    ]
    assert "Прочерк" in result["lines"][1]
    restricted = compose(packet(columns=(3, 2, 1), csv=csv))
    assert restricted["rows"] == result["rows"][1:2]
    assert compose(packet(columns=(1, 0), csv="А;Б\n1;2\n3;4", diff=False))["rows"] == [
        ["Б", "—", "6,00", "—"],
        ["А", "—", "4,00", "—"],
    ]


@pytest.mark.parametrize(
    "change",
    [
        ("Данные", 1, 1, None),
        ("Данные", 2, 1, "110.37"),
        ("Данные", 2, 1, Decimal("110.38")),
        ("Данные", 4, 1, Decimal("945.01")),
        ("Данные", 4, 0, "Итого исправлено"),
        ("Данные", 0, 2, "Доход, ₽"),
        ("Данные", 0, 1, "Номер\u202e"),
        ("Сверка", 1, 1, "Совпало"),
        ("Сверка", 1, 2, 951),
        ("Сверка", 1, 3, 940),
        ("Сверка", 1, 4, 5),
        ("Сверка", 1, 5, 1),
        ("Сверка", 1, 6, 1),
    ],
)
def test_inconsistent_book_fails_even_if_short_summary_is_left_intact(change):
    data = packet()
    sheets = read_book(b64decode(data["book"]))
    sheet, i, j, value = change
    sheets[sheet][i][j] = value
    data["book"] = encode(workbook(sheets))
    assert process(json.dumps(data).encode()) == {"ok": False}


def test_substituted_audit_untrusted_options_and_paths_are_refused():
    data = packet()
    for changed in (
        {"audit": packet(columns=(3,))["audit"]},
        {"count": 1},
        {"count": True},
        {"different": 1},
        {"out": "path"},
        {"audit": "?"},
        {"book": "PK\x03\x04"},
    ):
        assert process(json.dumps(data | changed).encode()) == {"ok": False}
    assert process(b"X" * (3_000_000 + 1)) == {"ok": False}


def test_hostile_title_is_plain_text_in_both_views():
    heading = '<svg onload="x()"> & </td><script>alert(1)</script>'
    result = compose(packet(csv=f"Отдел;{heading}\nА;1\nИтого;5"))
    doc = b64decode(result["body"])
    html = markup(doc).decode()
    assert read_document(doc)[1][0][1][0] == heading
    assert "<svg " not in html and "<script>" not in html and "&lt;svg " in html
    assert "default-src 'none'" in CSP and "sandbox" in CSP


class Transport:
    def __init__(self):
        self.events = []

    def send(self, *args):
        self.events.append(args)


def test_intercept_only_one_document_and_deny_favicon_and_navigation():
    preview = Preview.__new__(Preview)
    preview.pipe = Transport()
    preview.delivered = False
    preview.session = "isolated"
    preview.payload = "bG9jYWw="

    def request(address=URL, method="GET", kind="Document"):
        preview.event(
            {
                "sessionId": "isolated",
                "method": "Fetch.requestPaused",
                "params": {
                    "resourceType": kind,
                    "requestId": "test",
                    "request": {"url": address, "method": method},
                },
            }
        )

    for addr, method in [
        ("http://127.0.0.1/other", "GET"),
        (URL, "POST"),
        ("https://example.invalid", "GET"),
    ]:
        with pytest.raises(Closed):
            request(addr, method)
        assert not preview.delivered
    request()
    request("http://127.0.0.1/favicon.ico", kind="Other")
    with pytest.raises(Closed):
        request()
    assert [name for name, _, _ in preview.pipe.events] == ["Fetch.failRequest"] * 3 + [
        "Fetch.fulfillRequest",
        "Fetch.failRequest",
        "Fetch.failRequest",
    ]
    assert not preview.payload


def test_visible_capture_requires_own_nonminimized_window():
    class Pipe:
        def call(self, cmd, params, *, on_event):
            assert cmd == "Browser.getWindowForTarget"
            assert params == {"targetId": "own"}
            return {"windowId": 5, "bounds": self.bounds}

    page = Preview.__new__(Preview)
    page.id = "own"
    page.pipe = Pipe()
    for state, w, h in (
        ("minimized", 1024, 700),
        ("normal", 678, 700),
        ("normal", 1024, 489),
    ):
        page.pipe.bounds = {"windowState": state, "width": w, "height": h}
        with pytest.raises(ValueError):
            page.check_window()
    page.pipe.bounds = {"windowState": "normal", "width": 1024, "height": 700}
    page.check_window()


def test_already_cancelled_does_not_launch_a_browser(monkeypatch):
    from threading import Event

    from integrations.office import statement_browser as browser

    stop = Event()
    stop.set()
    record = compose(packet())
    monkeypatch.setattr(
        browser, "view", lambda *a, **kw: pytest.fail("Запуск браузера после отмены")
    )
    with pytest.raises(ValueError):
        browser.serve({"body": record["body"], "capture": True, "visible": True}, stop)


@pytest.mark.parametrize("blocked, attempts", [(0, 1), (2, 3), (8, 6)])
def test_only_cleanup_repeats_after_a_locked_profile(
    monkeypatch, tmp_path, blocked, attempts
):
    from integrations.office import statement_browser as browser

    class Locked:
        name = tmp_path
        calls = 0

        def cleanup(self):
            self.calls += 1
            if self.calls <= blocked:
                error = PermissionError()
                error.winerror = 32
                raise error

    profile = Locked()
    monkeypatch.setattr(browser.tempfile, "TemporaryDirectory", lambda **kw: profile)
    monkeypatch.setattr(browser.time, "sleep", lambda sec: None)
    work = []
    try:
        with browser.private_profile() as root:
            work.append(root)
    except PermissionError:
        assert blocked >= attempts
    else:
        assert blocked < attempts
    assert work == [tmp_path] and profile.calls == attempts


@pytest.mark.parametrize("different", [True, False])
def test_reopen_unrelated_letter_verifies_numeric_agreement_and_no_source(different):
    data = packet(
        columns=(1, 2),
        csv="Регион;Пошлина;Налог\nГоры;0,52;-15,51\nНизина;17,9;14,45\nИтого;18,42;1,06\n",
        diff=different,
    )
    built = compose(data)
    pair = {"summary": data["audit"], "report": built["body"]}
    see = process(json.dumps(pair).encode())
    assert (
        see["rows"] == built["rows"]
        and see["count"] == 2
        and see["different"] == different
    )
    assert see["rows"][-1] == ["Налог", "1,06", "−1,06", "−2,12"]
    for kind, value in pair.items():
        damaged = {**pair, kind: encode(b64decode(value) + b"private")}
        assert process(json.dumps(damaged).encode()) == {"ok": False}
    for new in (
        {"report": compose(packet())["body"]},
        {"summary": data["book"]},
        {"extra": True},
    ):
        assert process(json.dumps({**pair, **new}).encode()) == {"ok": False}
    sheet = read_book(b64decode(data["audit"]))
    for index, val in [(2, None), (3, Decimal("-1.05")), (4, Decimal("0.00")), (5, 3)]:
        last = sheet["Сверка"][-1]
        orig = last[index]
        last[index] = val
        assert process(
            json.dumps({**pair, "summary": encode(workbook(sheet))}).encode()
        ) == {"ok": False}
        last[index] = orig
