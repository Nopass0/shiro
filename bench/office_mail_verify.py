"""Проверить искусственную ведомость, выходные файлы и запись действий Rust.

python -B -m bench.office_mail_verify staging/office-mail
"""

import argparse
import csv
import hashlib
import io
import json
import re
import struct
import zipfile
from decimal import Decimal
from email import policy
from email.parser import BytesParser
from pathlib import Path

from shira.deskwork.office import read_book


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def amount(s):
    return Decimal(s.replace(",", "."))


def ru(n):
    return f"{n:,.2f}".replace(",", " ").replace(".", ",").replace("-", "−")


def audit_bytes(attachment):
    check(len(attachment) < 64 << 10, "Размер вложения")
    with zipfile.ZipFile(io.BytesIO(attachment)) as z:
        check(
            sorted(z.namelist())
            == sorted(
                [
                    "[Content_Types].xml",
                    "_rels/.rels",
                    "xl/styles.xml",
                    "xl/worksheets/sheet1.xml",
                    "xl/_rels/workbook.xml.rels",
                    "xl/workbook.xml",
                ]
            ),
            "Во вложении есть дополнительные части или метаданные",
        )
        check(
            sum(i.file_size for i in z.infolist()) < 128 << 10,
            "Слишком большое вложение",
        )
        for item in z.infolist():
            block = z.read(item)
            check(
                not item.comment and not item.extra and not z.comment, "Лишние поля ZIP"
            )
            check(
                not any(
                    s.encode() in block
                    for s in ("Сектор-", "Партии", "Возвраты", "Код 10", "Выручка 2")
                ),
                "Утечка через вложение",
            )
    return read_book(attachment)


def verify(folder):
    record = json.loads((folder / "route.json").read_bytes())
    events = record["events"]
    check(events[-1]["kind"] == "checked", "Клиент не закончил проверку")
    check(
        [e["ms"] for e in events] == sorted(e["ms"] for e in events), "Порядок событий"
    )
    steps = [e["detail"] for e in events if e["kind"] == "frame"]
    driver = [e["detail"]["label"] for e in events if e["kind"] == "driver"]
    check(
        driver
        == [
            "Авто",
            "Точка с запятой",
            "Сверь заказы и сумму без объёма",
            "Выбрать по окну",
            "Следующий",
            "Следующий",
            "К сохранению",
            "Сохранить новый XLSX",
            "Подготовить письмо",
            "Сохранить черновик EML",
        ],
        "Внешние подтверждения не соответствуют сценарию",
    )
    n = record["captures"]
    check(4 <= n <= 80 and n % 2 == 0, "Нет двойного просмотра")
    check(
        [s["stage"] for s in steps]
        == [
            "start",
            "separator",
            "options",
            "loaded",
            "prompt",
            *["scan"] * n,
            "selected",
            "middle",
            "last",
            "verify",
            "saved",
            "draft",
            "finished",
        ],
        "Порядок этапов",
    )
    files = {}
    for step in steps:
        name = step["file"]
        check(
            re.fullmatch(r"\d+-[a-z]+\.png", name) and name not in files, "Имя снимка"
        )
        check(step["capture"] == (step["stage"] == "scan"), "Неверный тип снимка")
        frame = (folder / name).read_bytes()
        check(
            frame[:8] == b"\x89PNG\r\n\x1a\n"
            and struct.unpack(">II", frame[16:24]) == (1120, 870),
            "Размер кадра",
        )
        files[name] = sha(frame)
    source = (folder / "Партии.csv").read_bytes()
    check(
        sha(source)
        == "bc86528b586a1e148d925a3bca76f82905dd53a947b6847eca332544c4f4e43d",
        "Изменён исходный CSV",
    )
    rows = list(csv.reader(io.StringIO(source.decode("utf8")), delimiter=";"))
    check(
        len(rows) == 130 and all(len(row) == 34 for row in rows),
        "Размер исходной таблицы",
    )
    check(
        [row[0] for row in rows[1:-1]] == [f"Сектор-{i:03}" for i in range(1, 129)],
        "Строки исходной таблицы",
    )
    output_dir = folder / "Сверка Shiro"
    xlsx = (output_dir / "Партии — сверка.xlsx").read_bytes()
    eml = (output_dir / "Черновик сверки 01.eml").read_bytes()
    book = read_book(xlsx)
    check(list(book) == ["Данные", "Сверка"], "Листы локальной книги")
    data = book["Данные"]
    audit = book["Сверка"]
    check(len(data) == len(rows) and data[0] == rows[0], "Заголовки локальной книги")
    targets = ["Поставки", "Возвраты", "Выручка, ₽"]
    indices = [rows[0].index(name) for name in targets]
    check([line[0] for line in audit[1:]] == targets, "Состав проверки в XLSX")
    for line, raw in zip(data[1:-1], rows[1:-1], strict=True):
        check(
            line == [amount(s) if i in indices else s for i, s in enumerate(raw)],
            "Значения строк локальной книги",
        )
    totals = [rows[-1][0]]
    changes = []
    out = {}
    phrases = []
    for i, label in enumerate(rows[0][1:], 1):
        old = amount(rows[-1][i])
        new = sum(amount(r[i]) for r in rows[1:-1])
        delta = new - old
        totals.append(new if i in indices else rows[-1][i])
        if delta:
            changes.append(i)
        if i not in indices:
            continue
        status = "Расхождение" if delta else "Совпало"
        check(
            audit[indices.index(i) + 1]
            == [label, status, old, new, delta, 128, 0, None],
            "Сравнение суммы и отклонения",
        )
        out[label] = {"old": ru(old), "new": ru(new), "delta": ru(delta)}
        if delta:
            phrases.append(
                f"{label} — {ru(new)} (было {ru(old)}, разница {ru(delta)})."
            )
    check(changes == [2, 21, 33] and data[-1] == totals, "Изменены лишние итоги")
    mail = BytesParser(policy=policy.default).parsebytes(eml)
    check(
        mail["X-Unsent"] == "1"
        and sorted(mail.keys())
        == ["Content-Type", "MIME-Version", "Subject", "X-Unsent"],
        "Черновик с лишними заголовками",
    )
    check(mail["Subject"] == "Расхождения в итогах таблицы", "Тема письма")
    check(not mail.defects and len(list(mail.iter_parts())) == 2, "Состав MIME")
    body = mail.get_body(preferencelist=("plain",)).get_content()
    check(all(p in body for p in phrases), "Числа в тексте письма")
    check(
        not any(
            s in body for s in ("Сектор-", "Партии", "Возвраты", "Код 10", "Выручка 2")
        ),
        "Лишние значения в письме",
    )
    (attachment,) = mail.iter_attachments()
    check(attachment.get_filename() == "Сверка.xlsx", "Имя вложения")
    blob = attachment.get_payload(decode=True)
    check(
        audit_bytes(blob) == {"Сверка": [audit[i][:6] for i in (0, 1, 3)]},
        "Во вложении должны быть только два расхождения",
    )
    return {
        "transport": record["transport"],
        "render": record["render"],
        "elapsed_ms": events[-1]["ms"],
        "driver_clicks": len(driver),
        "screenshots": len(steps),
        "scan_captures": n,
        "rows": 128,
        "numeric_columns": 33,
        "selected": out,
        "attachment": ["Поставки", "Выручка, ₽"],
        "recipient": False,
        "sent": False,
        "source_sha256": sha(source),
        "book_sha256": sha(xlsx),
        "draft_sha256": sha(eml),
        "attachment_sha256": sha(blob),
        "frames_sha256": sha("".join(files.values()).encode()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    result = verify(args.folder)
    data = json.dumps(result, ensure_ascii=False, indent=2)
    print(data)
    (args.folder / "checked.json").write_text(data + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
