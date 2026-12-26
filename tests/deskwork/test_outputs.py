from __future__ import annotations

from dataclasses import replace
from datetime import date
from decimal import Decimal
from email import policy
from email.parser import BytesParser
from hashlib import sha256
from zipfile import ZipFile

import pytest

from shira.deskwork import Deskwork
from shira.deskwork.formats import (
    csv_bytes,
    csv_rows,
    encode_mail,
    read_mail,
    read_page,
)
from shira.deskwork.office import Formula, read_book, read_document, workbook
from shira.deskwork.spec import INDEX, OUT


def _failed(session):
    verdict = session.check()
    assert not verdict["ok"] and verdict["score"] < 1
    return {k["id"] for k in verdict["checks"] if not k["ok"]}


def test_genuine_package_structure_and_public_previews(solved):
    state = solved.observe()
    known = {f["path"] for f in state["files"]}
    for record in state["files"]:
        path = record["path"]
        file = solved.path / path
        p = solved.preview(path)
        assert p["ok"] and len(p["text"]) <= 5000 and len(p["rows"]) <= 31
        assert all(isinstance(v, str) for row in p["rows"] for v in row)
        if file.suffix == ".html":
            assert p["open_path"] == str(file)
            assert p["sha256"] == sha256(file.read_bytes()).hexdigest()
            assert all(a["path"] in known for a in p["links"])
        else:
            assert p["open_path"] is None and p["sha256"] is None
        if file.suffix in (".xlsx", ".docx"):
            with ZipFile(file) as archive:
                assert archive.testzip() is None
                assert "[Content_Types].xml" in archive.namelist()
                assert "_rels/.rels" in archive.namelist()
                assert all(
                    not n.endswith((".bin", ".exe", ".vbs")) for n in archive.namelist()
                )
                if file.suffix == ".xlsx":
                    assert b"<workbook " in archive.read("xl/workbook.xml")
                    assert b"<pane " in archive.read("xl/worksheets/sheet1.xml")
                else:
                    assert b"<w:tbl>" in archive.read("word/document.xml")
    book = read_book((solved.path / OUT["book"]).read_bytes())
    rows = book["Реестр"]
    assert all(type(row[1]) is date for row in rows[1:])
    assert any(isinstance(r[12], Decimal) for r in rows[1:])
    formula = book["Сводка"][-1][4]
    assert isinstance(formula, Formula)
    assert sum(r[12] for r in rows[1:] if r[12] is not None) == formula.value
    doc = read_document((solved.path / OUT["document"]).read_bytes())
    assert doc[1][0][1][0] == str(len(rows) - 1)
    msg = BytesParser(policy=policy.default).parsebytes(
        (solved.path / OUT["draft"]).read_bytes()
    )
    assert msg["X-Unsent"] == "1" and str(msg["To"]).endswith(".invalid")
    assert not msg["Cc"] and not msg["Bcc"] and msg["In-Reply-To"]
    parts = list(msg.iter_attachments())
    assert len(parts) in (2, 3)
    for p in parts:
        dest = solved.path / "Результат" / p.get_filename()
        assert dest.read_bytes() == p.get_payload(decode=True)


def test_real_catalog_anchors_and_complete_imports(solved):
    page = read_page((solved.path / OUT["proof"]).read_bytes())
    for _, cells, href in page.records:
        resource, anchor = href.split("#")
        path = (solved.path / "Результат" / resource).resolve()
        assert path.parent == solved.path / "Сайт"
        target = read_page(path.read_bytes())
        item = next(v for code, v, _ in target.records if code == anchor)
        assert item[0] == cells[0] and item[2] == cells[1]
    index = solved.preview(INDEX)
    assert len(index["links"]) >= 3
    first = index["links"][0]["path"]
    target = solved.path / first
    target.write_text("<p>Личные данные</p>", encoding="utf-8")
    assert not solved.preview(first)["ok"]
    assert not solved.preview(INDEX)["ok"]
    assert "inputs" in _failed(solved)


def test_regrading_is_not_a_cursor_or_checksum_test(solved):
    path = solved.path / OUT["book"]
    book = read_book(path.read_bytes())
    # Preserve the total while corrupting two rows in opposite directions.
    priced = [r for r in book["Реестр"][1:] if r[12] is not None]
    priced[0][12] += Decimal("0.01")
    priced[1][12] -= Decimal("0.01")
    path.write_bytes(workbook(book))
    failed = _failed(solved)
    assert "amounts" in failed and "formulas" not in failed and "registry" not in failed
    assert solved.observe()["status"] == "done"
    assert not solved.preview(OUT["book"])["ok"]
    assert not Deskwork.open(solved.path).check()["ok"]


@pytest.mark.parametrize(
    "change", ["formula", "cache", "group", "link", "missing", "order", "issues"]
)
def test_independent_workbook_checks(solved, change):
    path = solved.path / OUT["book"]
    book = read_book(path.read_bytes())
    reg = book["Реестр"]
    groups = book["Сводка"]
    if change in ("formula", "cache"):
        n = groups[-1][4]
        groups[-1][4] = (
            Formula("SUM(E2:E2)", n.value)
            if change == "formula"
            else Formula(n.expression, n.value + 1)
        )
        expected = "formulas"
    elif change == "group":
        groups[1][2] += 1
        expected = "groups"
    elif change == "link":
        reg[1][-1] = "../Сайт/index.html"
        expected = "links"
    elif change == "missing":
        row = next(r for r in reg[1:] if r[12] is None)
        row[12] = Decimal(0)
        expected = "amounts"
    elif change == "order":
        reg[1], reg[2] = reg[2], reg[1]
        expected = "registry"
    else:
        book["Расхождения"].pop()
        expected = "flagged"
    path.write_bytes(workbook(book))
    assert expected in _failed(solved)


def test_check_csv_discrepancy_and_html_provenance(solved):
    csv = solved.path / OUT["csv"]
    rows = csv_rows(csv.read_bytes())
    rows[1][2] = "Другая причина"
    csv.write_bytes(csv_bytes(rows))
    html = solved.path / OUT["proof"]
    text = html.read_text(encoding="utf8")
    assert "#p" in text
    html.write_text(text.replace("#p", "#q", 1), encoding="utf8")
    assert {"csv", "proof"} <= _failed(solved)
    assert solved.preview(OUT["proof"])["open_path"] is None


@pytest.mark.parametrize(
    "change,expected",
    [
        ("attachment", "attachments"),
        ("recipient", "draft"),
        ("number", "body"),
        ("reply", "draft"),
        ("sent", "draft"),
    ],
)
def test_mail_requires_unsent_status_recipient_body_thread_and_exact_files(
    solved, change, expected
):
    path = solved.path / OUT["draft"]
    email = read_mail(path.read_bytes())
    if change == "attachment":
        first = next(iter(email.attachments))
        email.attachments[first] += b"stale"
    elif change == "recipient":
        email = replace(email, recipient="second@example.invalid")
    elif change == "number":
        email = replace(email, text=email.text.replace("Итого — ", "Итого — 547"))
    elif change == "reply":
        email = replace(email, reply="<unrelated@example.invalid>")
    else:
        email = replace(email, draft=False)
    path.write_bytes(encode_mail(email, date(2025, 1, 1)))
    assert expected in _failed(solved)


@pytest.mark.parametrize("key", ["csv", "book", "proof", "document", "draft"])
def test_incomplete_or_corrupt_files_are_reported(solved, key):
    path = solved.path / OUT[key]
    path.write_bytes(b"not a document")
    assert _failed(solved)
    path.unlink()
    assert _failed(solved)
