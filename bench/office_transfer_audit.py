"""Повторный расчёт по учебным файлам pair_transfer без клиента и генератора.

Разбирает только лабораторный профиль CSV и OOXML. Заранее выбранный путь
не раскрывает историю документов. Верификатор не открывает программы, ничего
не извлекает на диск и не использует сеть, книги с формулами не поддерживает.
"""

import argparse
import csv
import json
import re
from decimal import Decimal as D
from email import policy
from email.parser import BytesParser
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


def expect(ok, message):
    if not ok:
        raise ValueError(message)


def read(file):
    expect(
        file.is_file() and not file.is_symlink() and file.stat().st_size <= 96 * 1024,
        "Нужен исходный небольшой файл лаборатории",
    )
    return file.read_bytes()


def xml(z, name):
    info = z.infolist()
    expect(
        len(info) <= 128
        and len(info) == len(set(z.namelist()))
        and sum(f.file_size for f in info) <= 2 << 20,
        "Неожиданный размер или состав архива",
    )
    data = z.read(name)
    expect(b"<!DOCTYPE" not in data and b"\0" not in data, "Незнакомый XML")
    return ET.fromstring(data)


def book(data):
    with ZipFile(BytesIO(data)) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            shared = ["".join(c.itertext()) for c in xml(z, "xl/sharedStrings.xml")]
        pages = []
        for name in sorted(z.namelist()):
            if not re.fullmatch(r"xl/worksheets/sheet[1-9].xml", name):
                continue
            page = []
            for row in xml(z, name).find("{*}sheetData"):
                values = []
                for c in row:
                    expect(c.find("{*}f") is None, "В отчёте найдена формула")
                    text = "".join(c.itertext())
                    if c.get("t") == "s":
                        text = shared[int(text)]
                    values.append(text)
                page.append(values)
            pages.append(page)
        return pages


def report(data):
    with ZipFile(BytesIO(data)) as z:
        (table,) = xml(z, "word/document.xml").findall(".//{*}tbl")
        return [
            [
                "".join(t.text or "" for t in cell.findall(".//{*}t"))
                for cell in row.findall("{*}tc")
            ]
            for row in table.findall("{*}tr")[1:]
        ]


def mail(data, rows):
    message = BytesParser(policy=policy.default).parsebytes(data)
    expect(
        {k.lower() for k in message}
        == {"x-unsent", "mime-version", "subject", "content-type"}
        and len(message.keys()) == 4
        and message["X-Unsent"] == "1"
        and not message.defects,
        "Нужен локальный черновик без адресатов",
    )
    body = message.get_body(preferencelist=("plain",)).get_content()
    expect(not any(key in body for key in rows), "В письме есть ключи заказов")
    return body, [p.get_payload(decode=True) for p in message.iter_attachments()]


def value(s):
    s = s.replace(",", ".").replace("−", "-")
    expect(re.fullmatch(r"-?\d{1,9}(?:\.\d{1,2})?", s), "Некорректная сумма")
    return D(s)


def cents(s):
    return int(value(s) * 100)


def check_pair(left, right, pair):
    src = {r[1]: number for number, r in enumerate(left[1:], 2)}
    dst = {r[1]: number for number, r in enumerate(right[1:-1], 2)}
    expect(src.keys() == dst.keys() and len(src) == 16, "Ключи книг не совпали")
    out, selected, ledger = book(read(pair / "Сопоставление 01.xlsx"))
    filtered = []
    audit = {}
    income = []
    for key, i in src.items():
        j = dst[key]
        a, b = cents(left[i - 1][2]), cents(right[j - 1][0])
        audit[key] = (str(i), str(j), a, b, b - a)
        income.append(cents(right[j - 1][2]) - cents(left[i - 1][0]))
        if abs(b - a) > 10000:
            filtered.append(key)
    summary = {row[0]: row[1] for row in out if len(row) == 2}
    mismatches = sum(v[-1] != 0 for v in audit.values())
    cost = sum(v[3] for v in audit.values())
    prior = cents(right[-1][0])
    expect(
        mismatches == int(summary["Разные значения"]) == 6
        and len(filtered) == int(summary["Подходит строк"]) == 2
        and int(summary["Совпало"]) == len(audit) - mismatches
        and cents(summary["Первая по строкам"]) == cost
        and cents(summary["Вторая по строкам"]) == cost
        and cents(summary["Вторая по прежнему итогу"]) == prior
        and cents(summary["Отклонение второй"]) == cost - prior
        and cents(summary["Вторая минус первая"]) == 0
        and sum(v[-1] for v in audit.values()) == 0
        and sum(income) == 0
        and max(map(abs, income)) <= 10000,
        "Нарушены условие отбора или контрольная сумма",
    )
    for page, keys in [(selected, filtered), (ledger, src)]:
        expect(
            sorted(r[0] for r in page[1:]) == sorted(keys), "Неверный отбор по ключам"
        )
        for key, status, i, j, a, b, d in page[1:]:
            expect(
                (i, j, cents(a), cents(b), cents(d)) == audit[key]
                and status == ("Совпало" if cents(d) == 0 else "Разные значения"),
                "Расхождение в книге сопоставления",
            )
    body, (count,) = mail(read(pair / "Черновик сверки 01.eml"), src)
    expect(
        book(count)
        == [
            [
                ["Что проверить", "Число записей"],
                ["Разницы по условию", str(len(filtered))],
            ]
        ]
        and f"Разницы по условию — {len(filtered)}." in body,
        "Вместо количества приложены другие сведения",
    )
    return {
        "rows": len(audit),
        "differences": mismatches,
        "income_included": sum(abs(n) > 10000 for n in income),
        "cost_included_cents": sorted(audit[k][-1] for k in filtered),
        "cost_excluded_nonzero_cents": sorted(
            x[-1] for x in audit.values() if 0 < abs(x[-1]) <= 10000
        ),
    }


def verify(root):
    left = list(
        csv.reader(
            read(root / "Начисления.csv").decode("utf-8-sig").splitlines(),
            delimiter=";",
        )
    )
    (right,) = book(read(root / "Возвраты.xlsx"))
    expect(
        len(left) == 17
        and len(right) == 18
        and left[0] == ["Доход чистый ₽", "Номер заказа", "Расходы старые ₽"]
        and right[0] == ["Расходы новые ₽", "Код заказа", "Доход валовый ₽"]
        and right[-1][1] == "Итого",
        "Неверная форма исходных книг",
    )
    checks = check_pair(left, right, root / "Сверка Shiro")
    folder = root / "Сверка Shiro 01"
    copy, full = book(read(folder / "Сверка.xlsx"))
    original = read(folder / "Отчёт по сверке.docx")
    keys = [r[1] for r in right[1:-1]]
    body, (xls, doc) = mail(read(folder / "Черновик сверки 01.eml"), keys)
    (short,) = book(xls)
    word = report(doc)
    _, (other_xls, changed_doc) = mail(read(root / "Изменено.eml"), keys)
    modified = report(changed_doc)
    expect(
        len(copy) == len(right)
        and copy[0] == right[0]
        and copy[-1][1] == "Итого"
        and len(full) == len(short) == 3
        and len(word) == len(modified) == 2
        and original == doc
        and xls == other_xls
        and other_xls != read(folder / "Сверка.xlsx")
        and not any(k in str(short) + str(word) for k in keys),
        "Неверное содержимое двух вложений",
    )
    for a, b in zip(copy[1:-1], right[1:-1], strict=True):
        expect(
            a[1] == b[1] and all(cents(a[j]) == cents(b[j]) for j in (0, 2)),
            "Изменилась строка",
        )
    totals = []
    for k, column in enumerate((0, 2)):
        prior = cents(right[-1][column])
        calculated = sum(cents(row[column]) for row in right[1:-1])
        row = [prior, calculated, calculated - prior]
        expect(cents(copy[-1][column]) == calculated, "Неверный пересчёт итога")
        for found, offset in ((full[k + 1], 2), (short[k + 1], 2), (word[k], 1)):
            expect(
                found[0] == right[0][column]
                and list(map(cents, found[offset : offset + 3])) == row,
                "Сводки не подтверждают расчёт",
            )
        label, old, amount, delta = word[k]
        expect(
            f"{label} — {amount} (было {old}, разница {delta})." in body.splitlines(),
            "Числа из отчёта отсутствуют в тексте письма",
        )
        totals.append(row)
    expect(
        modified[0] == word[0]
        and modified[1][:2] == word[1][:2]
        and len(modified[1]) == 4
        and all(
            cents(a) - cents(b) == 1
            for a, b in zip(modified[1][2:], word[1][2:], strict=True)
        ),
        "Не подтверждена подмена на одну копейку",
    )
    return {
        **checks,
        "totals_cents": totals,
        "modified_total_cents": cents(modified[1][2]),
        "recipients": 0,
        "drafts": 2,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lab", type=Path)
    print(json.dumps(verify(p.parse_args().lab), ensure_ascii=False, indent=2))
