"""Из проверенного CSV в XLSX и при необходимости в документ или письмо.

Ни один входной адрес и текст письма не передаётся в ответ. Получателя
и транспорта отправки в стенде нет. На диск попадают только новые файлы.
"""

from __future__ import annotations

import csv
import io
import operator
from base64 import b64decode, b64encode
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser

from integrations.office.statement import compose
from integrations.office.totals import inspect
from shira.deskwork.office import read_book, read_document

from .native import FIELDS, wants
from .transport import digest, require

BOOK = "Сверка.xlsx"
WORD = "Сводка.docx"
MAIL = "Черновик.eml"
AUDIT = "Итоги.xlsx"
XLSX = "vnd.openxmlformats-officedocument.spreadsheetml.sheet"
OPS = {
    "gt": operator.gt,
    "ge": operator.ge,
    "lt": operator.lt,
    "le": operator.le,
    "eq": operator.eq,
}


def put(root, name, raw):
    require(
        name in (BOOK, WORD, MAIL, "Вложение.csv", "Обзор.png"), "Неизвестный результат"
    )
    path = root / name
    with path.open("xb") as f:
        f.write(raw)
    require(
        path.is_file() and not path.is_symlink() and path.read_bytes() == raw,
        "Неполная запись",
    )


def request(data, columns=()):
    return inspect(
        {
            "data": b64encode(data).decode("ascii"),
            "kind": "csv",
            "sheet": 0,
            "encoding": "auto",
            "separator": ";",
            "selected": list(columns),
            "audit": bool(columns),
        }
    )


def draft(audit, rows):
    msg = EmailMessage(policy=policy.SMTP)
    msg["Subject"] = "Сверка показателей"
    msg["X-Unsent"] = "1"
    msg.set_content(
        "Проверка завершена. Пересчитанные итоги по строкам.\n"
        + "\n".join(
            f"{name} — {actual}. Разница {delta}." for name, _, actual, delta in rows
        )
    )
    msg.add_attachment(
        audit, maintype="application", subtype=XLSX, filename=AUDIT, cte="base64"
    )
    msg.set_boundary("unseen-" + digest(audit)[:17])
    return msg.as_bytes()


def write_outputs(scene, goal, selected, raw, preview=None):
    calc = request(raw, selected)
    source = b64decode(calc["output"], validate=True)
    audit = b64decode(calc["audit"], validate=True)
    doc = compose(
        {
            "book": calc["output"],
            "audit": calc["audit"],
            "count": calc["row_count"],
            "different": False,
        }
    )
    totals = {
        a.split(",")[0]: int(v)
        for a, state, old, v, diff, n in read_book(audit)["Сверка"][1:]
    }
    require(set(totals) == set(wants(goal["fields"])), "Смена показателей")
    if goal["inspect"]:
        require(preview is not None, "Запрошен просмотр")
        preview(b64decode(doc["body"], validate=True), doc["rows"])
    rule = goal["condition"]
    actual = None
    allow = goal["mail"]
    if rule:
        actual = totals[FIELDS[rule["field"].bit_length() - 1]]
        allow = allow and OPS[rule["relation"]](actual, rule["value"])
    results = {BOOK: source}
    if goal["document"]:
        results[WORD] = b64decode(doc["body"], validate=True)
    if allow:
        results[MAIL] = draft(audit, doc["rows"])
    require((scene / "Вложение.csv").read_bytes() == raw, "Данные изменились")
    dest = scene / "Результат"
    dest.mkdir()
    for name, value in results.items():
        put(dest, name, value)
    return {
        "files": {key: digest(value) for key, value in results.items()},
        "rows": doc["rows"],
        "condition_value": actual,
        "drafted": allow,
    }


def verify_products(scene, trial, data, summary):
    """Своя арифметика на значениях CSV до просмотра полученной книги."""
    stream = csv.reader(
        io.StringIO(data.decode("utf-8-sig")), delimiter=";", strict=True
    )
    header, *body, footer = list(stream)
    require(
        footer[0] == "Итого" and len(body) == 6 and len(header) == 7,
        "Неожиданная форма",
    )
    require(header[0] == ("Район", "Бригада")[trial.names[2]], "Другой разрез")
    idx = sorted(
        header.index(k) for k in header[1:] if k.split(",")[0] in wants(trial.mask)
    )
    require(len(idx) == trial.mask.bit_count(), "Другая маска")
    expected = {}
    for j in idx:
        before = int(footer[j])
        actual = sum(int(row[j]) for row in body)
        expected[header[j]] = (before, actual, actual - before)
    letter = trial.letter
    value = None
    if trial.condition:
        field, verb, target = trial.condition
        label = {1: "Заказы, шт", 2: "Объём, шт", 4: "Сумма, ₽"}[field]
        value = expected[label][1]
        letter = (
            letter
            and {
                "gt": value > target,
                "ge": value >= target,
                "eq": value == target,
                "le": value <= target,
                "lt": value < target,
            }[verb]
        )
    require(
        summary["drafted"] == letter and summary["condition_value"] == value,
        "Ветвление",
    )
    target = scene / "Результат"
    paths = {BOOK}
    if trial.report:
        paths.add(WORD)
    if letter:
        paths.add(MAIL)
    require(
        not target.is_symlink()
        and target.is_dir()
        and {p.name for p in target.iterdir()} == paths == set(summary["files"]),
        "Набор файлов",
    )
    out = {}
    for key in paths:
        path = target / key
        require(
            not path.is_symlink() and 0 < path.stat().st_size < 128 << 10,
            "Неверный файл",
        )
        out[key] = path.read_bytes()
        require(digest(out[key]) == summary["files"][key], "Данные на диске")
    book = read_book(out[BOOK])
    got = book["Сверка"][1:]
    require(
        list(book) == ["Данные", "Сверка"] and [r[0] for r in got] == list(expected),
        "Поля сверки",
    )
    require(
        book["Данные"][0] == header and len(book["Данные"]) == len(body) + 2,
        "Состав таблицы",
    )
    for old, new in zip(body, book["Данные"][1:-1], strict=True):
        require(
            [int(v) if j in idx else v or None for j, v in enumerate(old)] == new,
            "Изменённые строки",
        )
    result = book["Данные"][-1]
    for j, key in enumerate(header):
        require(
            result[j] == (expected[key][1] if j in idx else footer[j]),
            "Итог не совпадает",
        )

    def number(v):
        return f"{v:,}".replace(",", " ").replace("-", "−") + ",00"

    check = []
    for r in got:
        label = r[0]
        b, t, d = expected[label]
        require(r[2:] == [b, t, d, len(body), 0, None], "Неверный расчёт")
        check.append([label, number(b), number(t), number(d)])
    require(check == summary["rows"], "Числа в сводке")
    if trial.report:
        _, tables = read_document(out[WORD])
        require(len(tables) == 1 and tables[0][1:] == check, "Сводка Word")
    if letter:
        eml = BytesParser(policy=policy.default).parsebytes(out[MAIL])
        require(
            not {k.casefold() for k in eml}
            & {"to", "cc", "bcc", "from", "sender", "reply-to", "message-id", "date"}
            and eml["X-Unsent"] == "1"
            and not eml.defects,
            "Небезопасный черновик",
        )
        items = list(eml.iter_attachments())
        require(len(items) == 1 and items[0].get_filename() == AUDIT, "Вложение ответа")
        note = eml.get_body(preferencelist=("plain",)).get_content()
        require(
            all(
                f"{field} — {total}. Разница {delta}." in note
                for field, _, total, delta in check
            ),
            "Неверная сводка письма",
        )
        short = read_book(items[0].get_payload(decode=True))
        require(
            list(short) == ["Сверка"]
            and short["Сверка"][1:] == [row[:6] for row in got],
            "Данные попали в ответ",
        )
    return expected
