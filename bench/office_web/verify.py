"""Second implementation of the business rules. Never executes saved HTML."""

from __future__ import annotations

import csv
import io
import re
import zipfile
import zlib
from email import policy
from email.errors import MessageError
from email.parser import BytesParser
from html.parser import HTMLParser
from xml.etree import ElementTree as ET

from .records import BOOK, DRAFT, HEAD, MAIN, PATCH, REPORT, Invalid, payloads

LABELS = {
    "search": "Найден нужный проект, показаны только письма с вложениями.",
    "sort": "Сначала выбраны новые письма.",
    "edition": "Выбран последний согласованный выпуск нужного отправителя.",
    "repair": "Восстановлена и повторно проверена копия этого выпуска.",
    "sources": "Обе загруженные таблицы совпадают с вложениями.",
    "criteria": "Использованы последние редакции, принятые заказы и нужный разрез.",
    "book": "Суммы, объём, число заказов и порядок строк в книге совпадают.",
    "document": "В отчёте сохранены заголовок, лидер, жирный итог и все строки.",
    "reply": "Черновик адресован автору выбранной цепочки и содержит ответ.",
    "attachments": "К черновику прикреплены именно сохранённые книга и отчёт.",
}


def truth(case, files):
    selected = case.last_approved()
    mail = BytesParser(policy=policy.default).parsebytes(
        files.read("mail", selected.mail)
    )
    attachments = list(mail.iter_attachments())
    if (
        mail["Message-ID"] != selected.ref
        or mail["Subject"] != selected.title
        or len(attachments) != 2
    ):
        raise Invalid("Изменилась структура письма.")
    parts = {part.get_filename(): part.get_payload(decode=True) for part in attachments}
    if (parts.get(MAIN), parts.get(PATCH)) != payloads(case.seed, selected.key):
        raise Invalid("Исходные вложения изменились.")
    # Find the latest edition by sorting, independently from the view's reducer.
    records = []
    for filename in (MAIN, PATCH):
        reader = csv.DictReader(
            io.StringIO(parts[filename].decode("utf-8-sig")), delimiter=";"
        )
        if tuple(reader.fieldnames or []) != HEAD:
            raise Invalid("В исходных данных другие столбцы.")
        records.extend(reader)
    records.sort(key=lambda r: int(r["Редакция"]))
    unique = {line["Заказ"]: line for line in records}
    rows = [r for r in unique.values() if r["Статус"] == "Принято"]
    grouped = []
    for item in sorted({r[case.dimension] for r in rows}):
        batch = [r for r in rows if r[case.dimension] == item]
        grouped.append(
            (
                item,
                len(batch),
                sum(int(r["Объём"]) for r in batch),
                sum(int(r["Цена"]) * int(r["Объём"]) for r in batch),
            )
        )
    grouped.sort(key=lambda r: -r[-1])
    result = [
        (case.dimension, "Заказов", "Объём", "Сумма, ₽"),
        *grouped,
        (
            "Итого",
            len(rows),
            sum(int(r["Объём"]) for r in rows),
            sum(int(r["Объём"]) * int(r["Цена"]) for r in rows),
        ),
    ]
    return parts, result


def sheet_values(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        path = "xl/worksheets/sheet1.xml"
        names = archive.namelist()
        if (
            len(names) != 6
            or names.count(path) != 1
            or archive.getinfo(path).file_size > 64_000
        ):
            raise Invalid("Не удалось прочитать книгу.")
        text = archive.read(path)
    if b"<!" in text:
        raise Invalid("Неизвестная структура книги.")
    root = ET.fromstring(text)
    result = []
    for row in root.findall("./{*}sheetData/{*}row"):
        values = []
        for cell in row.findall("./{*}c"):
            if cell.find("./{*}f") is not None:
                raise Invalid("Ожидалось число без формулы.")
            if cell.get("t") == "inlineStr":
                values.append(cell.findtext("./{*}is/{*}t", ""))
            else:
                values.append(int(cell.findtext("./{*}v", "")))
        result.append(tuple(values))
    return result


class ReadReport(HTMLParser):
    def __init__(self, data):
        super().__init__()
        self.rows = []
        self.parts = {}
        self.current = None
        self.feed(data.decode("utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "iframe", "object", "img", "link"}:
            raise Invalid("В отчёте есть внешнее содержимое.")
        if tag == "tr":
            self.rows.append([])
        if tag in {"h1", "strong", "p", "td", "th"}:
            self.current = tag

    def handle_endtag(self, tag):
        if self.current == tag:
            self.current = None

    def handle_data(self, data):
        if self.current in {"td", "th"}:
            self.rows[-1].append(data.strip())
        elif self.current:
            self.parts.setdefault(self.current, []).append(data.strip())

    def matches(self, case, values):
        return self.rows == [[str(v) for v in row] for row in values] and (
            self.parts.get("h1") == [case.heading]
            and self.parts.get("strong") == [f"Всего {values[-1][-1]} ₽"]
            and f"Лидер по сумме — {values[1][0]}." in self.parts.get("p", [])
        )


ERRORS = (
    ValueError,
    KeyError,
    IndexError,
    TypeError,
    OSError,
    UnicodeError,
    EOFError,
    MessageError,
    ET.ParseError,
    zlib.error,
    zipfile.BadZipFile,
    RuntimeError,
)


def check(session):
    files, case = session.files, session.case
    wanted = case.last_approved()
    checks = dict.fromkeys(LABELS, False)
    query, attached, order = session.selection
    checks.update(
        search=query.casefold() == case.project.casefold() and attached,
        sort=order == "new",
        edition=session.packed == wanted.key,
        repair=session.restored == wanted.key and session.verified,
        criteria=session.saved_settings == ("latest", "Принято", case.group, "big"),
    )
    try:
        contents, values = truth(case, files)
        checks["sources"] = all(files.read("work", k) == v for k, v in contents.items())
    except ERRORS:
        values = None
    if values:
        try:
            checks["book"] = sheet_values(files.read("out", BOOK)) == values
        except ERRORS:
            pass
        try:
            checks["document"] = ReadReport(files.read("out", REPORT)).matches(
                case, values
            )
        except ERRORS:
            pass
    try:
        msg = BytesParser(policy=policy.default).parsebytes(files.read("out", DRAFT))
        body = msg.get_body(("plain",))
        checks["reply"] = bool(
            msg["To"] == wanted.address
            and msg["In-Reply-To"] == wanted.ref
            and msg["Subject"] == "Re: " + wanted.title
            and body
            and len(re.findall(r"[А-Яа-яЁё]+", body.get_content())) >= 3
        )
        parts = list(msg.iter_attachments())
        checks["attachments"] = (
            len(parts) == 2
            and {p.get_filename() for p in parts} == {BOOK, REPORT}
            and all(
                p.get_payload(decode=True) == files.read("out", p.get_filename())
                for p in parts
            )
        )
    except ERRORS:
        pass
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "remaining": [LABELS[k] for k, v in checks.items() if not v],
    }
