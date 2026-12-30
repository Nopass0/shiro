"""Только новые синтетические XLSX, EML и DOCX в выделенном каталоге.

В рабочий каталог не заносятся реальные документы и пути пользователя.
Вся сверка в копейках. Связь документов проверяется до создания результата.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import random
import re
import tempfile
from decimal import Decimal
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from pathlib import Path

from integrations.office.envelope import attachment
from shira.deskwork.office import document, read_book, read_document, workbook

from .command import check
from .policy import BINS

BOOK = "Реестр.xlsx"
MAIL = "Заявка.eml"
RESULT = "Результат"
SHEET = "Итоги.xlsx"
REPORT = "Сводка.docx"
DRAFT = "Черновик.eml"
HEADER = ["Строка", "По книге", "По заявке", "Разница", "Состояние"]
TABLE = ["Строка", "Книга, руб.", "Заявка, руб.", "Разница, руб."]
XLSX = "vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def money(n):
    return f"{Decimal(n) / 100:.2f}".replace(".", ",")


def subject(goal):
    return f"{goal.kind.capitalize()} · заявка № {goal.order}"


def mail(title, body, filename, raw, *, draft=False):
    message = EmailMessage(policy=policy.SMTP)
    message["Subject"] = title
    if draft:
        message["X-Unsent"] = "1"
    message.set_content(body, charset="utf-8", cte="base64")
    major, minor = ("application", XLSX) if draft else ("text", "csv")
    message.add_attachment(
        raw, maintype=major, subtype=minor, filename=filename, cte="base64"
    )
    message.set_boundary("Shiro-" + sha(raw)[:28])
    return message.as_bytes()


def sample(seed, goal, count):
    """Три порядка независимы. Включены нулевая разница, ±1 копейка и рубли."""
    check(3 <= count <= 24, "size")
    r = random.Random(seed)
    delta = [-1, 1, 0] + [
        r.choice((0, r.randint(500, 9500), -r.randint(500, 9500)))
        for _ in range(count - 3)
    ]
    r.shuffle(delta)
    numbers = r.sample(range(1100, 9900), count)
    rows = {
        k: (n := r.randint(25181, 896540), n + d)
        for k, d in zip(numbers, delta, strict=True)
    }
    ledger = [["Строка", "По книге"]]
    for k in r.sample(numbers, count):
        ledger.append([k, Decimal(rows[k][0]) / 100])
    xlsx = workbook({subject(goal): ledger})
    lines = ["Заявка;Операция;Строка;Сумма"]
    for k in r.sample(numbers, count):
        lines.append(f"{goal.order};{goal.kind};{k};{money(rows[k][1])}")
    raw = ("\r\n".join(lines) + "\r\n").encode("utf-8-sig")
    eml = mail(
        subject(goal), "Сверьте строки с реестром. Учебный пример.", "Заявка.csv", raw
    )
    return {BOOK: xlsx, MAIL: eml}, [(n, *rows[n]) for n in r.sample(numbers, count)]


def new_sources(directory, data):
    directory.mkdir(exist_ok=False)
    for filename in (BOOK, MAIL):
        with (directory / filename).open("xb") as stream:
            stream.write(data[filename])
    return {k: sha(data[k]) for k in (BOOK, MAIL)}


def local(root, name):
    file = root / name
    check(
        not root.is_symlink()
        and not file.is_symlink()
        and file.is_file()
        and 0 < file.stat().st_size < 1 << 20,
        "file",
    )
    return file.read_bytes()


def originals(directory, hashes):
    check(
        set(hashes) == {BOOK, MAIL}
        and {p.name for p in directory.iterdir()} == {BOOK, MAIL},
        "source_names",
    )
    books = {name: local(directory, name) for name in hashes}
    check({name: sha(blob) for name, blob in books.items()} == hashes, "source_changed")
    return books


def fetch(books, goal):
    message = BytesParser(policy=policy.default).parsebytes(books[MAIL])
    check(not message.defects and message["Subject"] == subject(goal), "subject")
    kind, data = attachment(books[MAIL])
    check(kind == "csv", "csv")
    return data


def read_input(books, download, goal):
    check(fetch(books, goal) == download, "altered_download")
    book = read_book(books[BOOK])
    check(list(book) == [subject(goal)], "other_sheet")
    headings, *entries = book[subject(goal)]
    check(headings == ["Строка", "По книге"] and 3 <= len(entries) <= 24, "headers")
    plan = {}
    for k, n in entries:
        check(type(k) is int and 1000 <= k <= 9999 and k not in plan, "repeated_id")
        check(
            type(n) is Decimal
            and Decimal(1) <= n <= Decimal("99999.99")
            and n * 100 == int(n * 100),
            "ledger_value",
        )
        plan[k] = int(n * 100)
    rows = csv.reader(
        io.StringIO(download.decode("utf-8-sig")), delimiter=";", strict=True
    )
    check(next(rows, None) == ["Заявка", "Операция", "Строка", "Сумма"], "csv_header")
    result = {}
    for row in rows:
        check(len(row) == 4 and row[:2] == [str(goal.order), goal.kind], "csv_subject")
        check(
            re.fullmatch("[1-9][0-9]{3}", row[2])
            and re.fullmatch("[1-9][0-9]{0,4},[0-9]{2}", row[3]),
            "csv_data",
        )
        k = int(row[2])
        check(k in plan and k not in result, "duplicate_or_missing")
        cents = int(row[3].replace(",", ""))
        result[k] = (plan[k], cents)
    check(result.keys() == plan.keys(), "missing_item")
    return result


def outcomes(goal, table, assigned):
    check(assigned.keys() == table.keys() and len(assigned) >= 3, "incomplete_work")
    ledger = [HEADER]
    memo = [TABLE]
    counts = dict.fromkeys(BINS, 0)
    total = 0
    for n, (e, a) in sorted(table.items()):
        category = assigned[n]
        check(
            category == ("less" if a < e else "more" if a > e else "same"),
            "wrong_destination",
        )
        counts[category] += 1
        values = e, a, a - e
        total += a - e
        ledger.append([n, *(Decimal(v) / 100 for v in values), BINS[category]])
        memo.append([str(n), *(money(v) for v in values)])
    paragraphs = [
        f"Строк в реестре — {len(assigned)}. Совпали суммы в {counts['same']}.",
        f"Недостача — {counts['less']}. Избыток — {counts['more']}.",
        f"Заявка отличается от книги на {money(total)} руб.",
        "Перед закрытием смены проверьте все расхождения.",
    ]
    title = subject(goal)
    checked = workbook({"Сверка": ledger})
    note = document(title, paragraphs, [("Суммы по строкам", memo)], ledger=True)
    files = {SHEET: checked, REPORT: note}
    if goal.mail:
        body = "Здравствуйте!\n\n" + "\n".join(paragraphs) + "\nИтоги сверки прилагаю."
        files[DRAFT] = mail("Сверка. " + title, body, SHEET, checked, draft=True)
    return files


def audit(folder, goal, table):
    """Прочесть реальные сохранённые части и независимо получить суммы и статусы."""
    names = {REPORT, SHEET} | ({DRAFT} if goal.mail else set())
    check(
        not folder.is_symlink() and {x.name for x in folder.iterdir()} == names,
        "file_list",
    )
    files = {name: local(folder, name) for name in names}
    wb = read_book(files[SHEET])
    check(list(wb) == ["Сверка"], "wrong_tab")
    rows = wb["Сверка"]
    check(len(rows) == len(table) + 1 and rows[0] == HEADER, "wrong_count")
    differences = []
    for record, n in zip(rows[1:], sorted(table), strict=True):
        b, a = (Decimal(s).scaleb(-2) for s in table[n])
        dif = a - b
        name = {-1: "Недостача", 0: "Сходится", 1: "Избыток"}[int(dif.compare(0))]
        check(
            record == [n, b, a, dif, name]
            and all(isinstance(v, Decimal) for v in record[1:4]),
            "wrong_value",
        )
        differences.append(dif)
    paragraphs, notes = read_document(files[REPORT])
    check(
        len(notes) == 1 and len(notes[0]) == len(table) + 1 and notes[0][0] == TABLE,
        "word_count",
    )
    for i, row in enumerate(notes[0][1:], 1):
        expected = rows[i]
        check(
            row
            == [str(expected[0])]
            + [f"{v:.2f}".replace(".", ",") for v in expected[1:4]],
            "word_amount",
        )
    negatives = sum(d < 0 for d in differences)
    positives = sum(d > 0 for d in differences)
    exact = differences.count(0)
    total = format(sum(differences), ".2f").replace(".", ",")
    check(
        paragraphs
        == [
            subject(goal),
            f"Строк в реестре — {len(table)}. Совпали суммы в {exact}.",
            f"Недостача — {negatives}. Избыток — {positives}.",
            f"Заявка отличается от книги на {total} руб.",
            "Перед закрытием смены проверьте все расхождения.",
            "Суммы по строкам",
        ],
        "word_summary",
    )
    if goal.mail:
        draft = BytesParser(policy=policy.default).parsebytes(files[DRAFT])
        check(
            not draft.defects
            and draft["X-Unsent"] == "1"
            and draft["Subject"] == "Сверка. " + subject(goal)
            and set(map(str.lower, draft.keys()))
            == {"subject", "x-unsent", "mime-version", "content-type"}
            and len(draft.keys()) == 4,
            "route",
        )
        parts = list(draft.iter_parts())
        check(
            len(parts) == 2
            and parts[0].get_content_type() == "text/plain"
            and parts[1].get_filename() == SHEET
            and parts[1].get_content_type() == "application/" + XLSX
            and parts[1].get_payload(decode=True) == files[SHEET],
            "wrong_attachment",
        )
        check(
            parts[0].get_content().splitlines()
            == ["Здравствуйте!", "", *paragraphs[1:-1], "Итоги сверки прилагаю."],
            "body",
        )
    return {k: sha(files[k]) for k in sorted(files)}


def save(folder, goal, table, assigned, source, hashes, *, cancel=lambda: False):
    """Проверить группу в собственной временной папке до общего переименования."""
    target = folder / RESULT
    check(not target.exists() and not target.is_symlink(), "occupied")
    files = outcomes(goal, table, assigned)
    with tempfile.TemporaryDirectory(dir=folder, prefix=".dispatch-") as tmp:
        path = Path(tmp)
        for name, raw in files.items():
            with (path / name).open("xb") as stream:
                stream.write(raw)
        result = audit(path, goal, table)
        originals(source, hashes)
        check(not cancel(), "cancelled")
        check(not target.exists() and not target.is_symlink(), "occupied")
        os.rename(path, target)
    return result
