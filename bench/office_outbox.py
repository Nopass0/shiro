"""Новый CSV в каждом прогоне. Независимая сверка обеих сводок и черновика."""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import random
from decimal import Decimal
from email import policy
from email.parser import BytesParser
from pathlib import Path

from integrations.office.statement import compose, reopen
from integrations.office.totals import inspect
from shira.deskwork.office import read_book, read_document

from .office_proof.client import BOOK, GROUP, NAME, RESULT, require
from .office_receipt.bundle import digest, read
from .office_receipt.client import DRAFT

FILE = "Декабрь.csv"
BOOK_IN = "Отчёт филиалов.xlsx"
BAD = "Изменено.eml"
MARKER = b"shiro-outbox-v1"
TITLES = ("Аренда, ₽", "Доставка, ₽", "Услуги, ₽")
SPOKEN = ("Печать бирок, ₽", "Прокат, ₽")
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def amount(value):
    return (
        ("-" if value < 0 else "") + str(abs(value) // 100) + f",{abs(value) % 100:02}"
    )


def data(seed, change=0):
    rng = random.Random(seed)
    order = [0, 1, 2]
    rng.shuffle(order)
    sums = [
        rng.randint(86500, 98950) + change,
        rng.randint(25000, 49800),
        rng.randint(60500, 74000),
    ]
    prior = [sums[0] - 51 - change, sums[1], sums[2] + 32]
    rows = [["Отдел"] + [TITLES[k] for k in order]]
    seen = [0] * 3
    n = rng.randrange(9, 19)
    for j in range(n):
        numbers = (
            [rng.randrange(-1700, 9200) for _ in order]
            if j < n - 1
            else [a - b for a, b in zip(sums, seen)]
        )
        seen = [v + w for v, w in zip(seen, numbers)]
        rows.append([f"Группа Д-{j + 1:02d}"] + [amount(numbers[k]) for k in order])
    rows.append(["Итого"] + [amount(prior[k]) for k in order])
    return ("\r\n".join(";".join(row) for row in rows) + "\r\n").encode()


def totals(raw, chosen=()):
    lines = list(csv.reader(raw.decode("utf8").splitlines(), delimiter=";"))

    def dec(v):
        return Decimal(v.replace(",", "."))

    actual = {}
    for i, name in enumerate(lines[0][1:], 1):
        before = dec(lines[-1][i])
        total = sum(dec(row[i]) for row in lines[1:-1])
        actual[i] = [name, before, total, total - before]
    if chosen:
        keep = [i for i, row in actual.items() if row[0] in chosen]
        require(
            sorted(actual[i][0] for i in keep) == sorted(chosen), "Другие заголовки"
        )
    else:
        keep = sorted(sorted(actual, key=lambda n: -actual[n][2])[:2])
    return keep, [actual[k] for k in keep], len(lines) - 2


def generate(raw, chosen=()):
    columns, _, count = totals(raw, chosen)
    answer = inspect(
        {
            "kind": "csv",
            "sheet": 0,
            "encoding": "auto",
            "separator": ";",
            "data": base64.b64encode(raw).decode("ascii"),
            "selected": columns,
            "audit": True,
        }
    )
    check = compose(
        {
            "book": answer["output"],
            "audit": answer["audit"],
            "count": count,
            "different": False,
        }
    )
    return answer["audit"], check["body"]


def invalid(seed, source=data, chosen=()):
    xlsx, _ = generate(source(seed), chosen)
    _, docx = generate(source(seed, 1), chosen)

    def lines(s):
        return "".join(s[i : i + 76] + "\r\n" for i in range(0, len(s), 76))

    head = (
        "X-Unsent: 1\r\nMIME-Version: 1.0\r\nSubject: =?UTF-8?B?"
        + base64.b64encode("Замена".encode()).decode()
        + "?=\r\n"
    )
    start = "--Shiro-Local-Pair-01"
    wire = (
        head + 'Content-Type: multipart/mixed; boundary="Shiro-Local-Pair-01"\r\n\r\n'
    )
    wire += (
        start
        + "\r\nContent-Type: text/plain; charset=UTF-8\r\nContent-Transfer-Encoding: base64\r\n\r\n"
    )
    wire += lines(base64.b64encode("Пример замены".encode()).decode())
    for label, kind, part in (("Sverka.xlsx", XLSX, xlsx), ("Otchet.docx", DOCX, docx)):
        wire += f'{start}\r\nContent-Type: {kind}\r\nContent-Disposition: attachment; filename="{label}"\r\nContent-Transfer-Encoding: base64\r\n\r\n'
        wire += lines(part)
    return (wire + start + "--\r\n").encode("ascii")


def branch_data(seed, change=0):
    values = data(seed, change).decode("utf8")
    for name, new in zip(TITLES, ("Ремонт, ₽", "Связь, ₽", "Топливо, ₽"), strict=True):
        values = values.replace(name, new)
    return values.replace("Группа Д-", "Цех Ф-").replace("Отдел;", "Филиал;").encode()


def column_data(seed, change=0):
    """Самый крупный показатель названий не касается. Отбор по цене не пройдёт."""
    values = branch_data(seed, change).decode("utf8")
    for name, new in zip(
        ("Ремонт, ₽", "Связь, ₽", "Топливо, ₽"),
        (SPOKEN[0], "Фрахт, ₽", SPOKEN[1]),
        strict=True,
    ):
        values = values.replace(name, new)
    records = list(csv.reader(values.splitlines(), delimiter=";"))
    index = records[0].index("Фрахт, ₽")
    for row in (records[1], records[-1]):
        row[index] = amount(int(row[index].replace(",", "")) + 140000)
    return ("\r\n".join(";".join(row) for row in records) + "\r\n").encode()


def source_for(direct):
    if direct == "columns":
        return column_data, SPOKEN
    return (branch_data if direct == "xlsx" else data), ()


def external_book(raw):
    """Книга из другой библиотеки, с похожим первым листом и фильтрами."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    entries = list(csv.reader(raw.decode().splitlines(), delimiter=";"))
    book = Workbook()
    book.properties.creator = "Учебная книга для проверки"
    book.properties.title = "Внутренние сведения Ф-41"
    note = book.active
    note.title = "Справочно"
    note.append(entries[0])
    note.append(["Образец В-921", 350, 650, 950])
    note.append(["Итого", 350, 650, 950])
    sheet = book.create_sheet("Расходы")
    sheet.append(entries[0])
    for title, *values in entries[1:]:
        sheet.append([title, *(float(v.replace(",", ".")) for v in values)])
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = sheet.dimensions
    for letter in "ABCD":
        sheet.column_dimensions[letter].width = 20
    for c in sheet[1]:
        c.font = Font(bold=True, color="FFFFFFFF")
        c.fill = PatternFill("solid", fgColor="FF175045")
    for row in list(sheet.rows)[1:]:
        for cell in row[1:]:
            cell.number_format = '#,##0.00 "₽"'
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def prepare(folder, seed, direct=None):
    folder.mkdir(parents=True, exist_ok=False)
    d = folder / GROUP
    d.mkdir()
    source, chosen = source_for(direct)
    if direct in ("xlsx", "columns"):
        raw = external_book(source(seed))
        (d / BOOK_IN).write_bytes(raw)
        (folder / "source.sha256").write_text(digest(raw), encoding="ascii")
    else:
        (d / FILE).write_bytes(data(seed))
        (d / "Декабрь план.csv").write_bytes(data(seed + 1))
        (d / "Ноябрь.csv").write_bytes(data(seed + 2))
    (folder / BAD).write_bytes(invalid(seed, source, chosen))
    (folder / "fixture").write_bytes(MARKER)
    (folder / "seed.txt").write_text(str(seed), encoding="ascii")


def proof(folder, seed, direct=None):
    d = folder / GROUP
    out = d / RESULT
    require({p.name for p in out.iterdir()} == {BOOK, NAME, DRAFT}, "Лишний выход")
    require(not (d / "Отменено Shiro 01").exists(), "Папка не вернулась")
    sample, chosen = source_for(direct)
    if direct in ("xlsx", "columns"):
        input_bytes = read(d / BOOK_IN)
        require(
            digest(input_bytes) == read(folder / "source.sha256", 64).decode("ascii"),
            "Изменился исходный XLSX",
        )
        source = sample(seed)
        require({p.name for p in d.iterdir()} == {BOOK_IN, RESULT}, "Неожиданный файл")
    else:
        for i, file in enumerate((FILE, "Декабрь план.csv", "Ноябрь.csv")):
            require(read(d / file) == data(seed + i), "Источник был изменён")
        source = input_bytes = read(d / FILE)
    ids, expected, n = totals(source, chosen)
    if chosen:
        require(ids != totals(source)[0], "Отбор по цене дал то же решение")
    return proof_files(out, source, input_bytes, chosen, ids, expected, n)


def proof_files(out, source, input_bytes, chosen, ids, expected, n, *, layout=None):
    task = read(out / BOOK)
    word = read(out / NAME)
    letter = read(out / DRAFT)
    check = read_book(task)
    sheet = check["Сверка"]
    require(
        list(check) == ["Данные", "Сверка"]
        and len(check["Данные"]) == n + 2
        and len(sheet) == 3,
        "Неверная длина ведомости",
    )
    records = list(csv.reader(source.decode().splitlines(), delimiter=";"))
    # В рабочей копии заменяется только подвал выбранных сумм.
    # Исходные итоги остаются на листе «Сверка» и проверяются ниже.
    for i, row in zip(ids, expected, strict=True):
        records[-1][i] = str(row[2])
    if layout is not None:
        require(sorted(layout) == list(range(len(records[0]))), "Порядок столбцов")
    else:
        layout = list(range(len(records[0])))
    require(
        check["Данные"][0] == [records[0][j] for j in layout],
        "Не тот лист или заголовки",
    )
    for visible, original in zip(check["Данные"][1:], records[1:], strict=True):
        require(
            visible[layout.index(0)] == original[0]
            and len(visible) == len(original)
            and all(
                Decimal(str(visible[layout.index(k)]).replace(",", "."))
                == Decimal(original[k].replace(",", "."))
                for k in range(1, len(original))
            ),
            "В локальной копии не те исходные строки",
        )
    ids = [layout.index(k) for k in ids]
    for k, (row, (name, old, total, delta)) in enumerate(
        zip(sheet[1:], expected, strict=True)
    ):
        require(
            row == [name, "Расхождение", old, total, delta, n, 0, None]
            and sum(line[ids[k]] for line in check["Данные"][1:-1]) == total,
            "Неверный итог по строкам",
        )
    email = BytesParser(policy=policy.default).parsebytes(letter)
    require(
        sorted(email) == ["Content-Type", "MIME-Version", "Subject", "X-Unsent"]
        and email["X-Unsent"] == "1"
        and not any(p.defects for p in email.walk())
        and len(list(email.walk())) == 4
        and email.get_content_type() == "multipart/mixed",
        "Получатель или неподтверждённая разметка",
    )
    plain = email.get_body(preferencelist=("plain",)).get_content()
    require(
        all(
            s not in plain and s not in str(email["Subject"])
            for s in (
                "Отдел",
                "Декабрь",
                "Группа Д-",
                "Цех Ф-",
                "В-921",
                "Ф-41",
                "филиалов",
                "Код заказа",
                "Начисления.csv",
                "Возвраты.xlsx",
            )
        ),
        "Обнаружены исходные сведения",
    )
    a, b = email.iter_attachments()
    require(
        a.get_content_type() == XLSX
        and a.get_filename() == "Sverka.xlsx"
        and b.get_content_type() == DOCX
        and b.get_filename() == "Otchet.docx",
        "Другое имя или MIME",
    )
    audit = a.get_payload(decode=True)
    expected_xlsx, expected_docx = generate(source, chosen)
    require(
        read_book(audit) == {"Сверка": [row[:6] for row in sheet]}
        and base64.b64encode(audit).decode("ascii") == expected_xlsx
        and base64.b64encode(word).decode("ascii") == expected_docx
        and word == b.get_payload(decode=True),
        "Исходные строки или неверная сводка",
    )
    viewed = reopen(
        {
            "summary": a.get_payload().replace("\r\n", ""),
            "report": b.get_payload().replace("\r\n", ""),
        }
    )
    require(
        read_document(word)[1][0][1:] == viewed["rows"] and viewed["count"] == n,
        "Документы не совпадают",
    )
    return {
        "selected": ids,
        "rows": n,
        "totals": viewed["rows"],
        "source": digest(input_bytes),
        "workbook": digest(task),
        "summary": digest(audit),
        "document": digest(word),
        "message": digest(letter),
        "recipients": 0,
    }


def verify(folder, require_browser=False, direct=None, *, pair_apps=False):
    require(direct in (None, "csv", "xlsx", "columns"), "Неподдерживаемый источник")
    require(read(folder / "fixture") == MARKER, "Нет маркера")
    seed = int(read(folder / "seed.txt"))
    require(
        read(folder / BAD) == invalid(seed, *source_for(direct)),
        "Изменена проверка подмены",
    )
    files = proof(folder, seed, direct)
    return trace(folder, seed, files, require_browser, direct, pair_apps)


def trace(folder, seed, files, require_browser, direct, pair_apps):
    log = json.loads(read(folder / "route.json"))
    steps = []
    apps = {}
    receipts = []
    frames = drivers = scans = 0
    last = 0
    for idx, event in enumerate(log["events"]):
        now, t, p = event["ms"], event["kind"], event["detail"]
        require(last <= now < 210000, "Метки времени")
        last = now
        if t == "frame":
            stage = p["stage"]
            require(
                stage.isascii()
                and (
                    stage.isalpha()
                    or direct == "transfer"
                    and stage in ("approved_cost", "approved_income")
                )
                and p["file"] == f"{idx:02}-{stage}.png",
                "Имя кадра",
            )
            pic = read(folder / p["file"], 2 << 20)
            require(
                pic[:8] == b"\x89PNG\r\n\x1a\n"
                and int.from_bytes(pic[16:20], "big") == 892
                and int.from_bytes(pic[20:24], "big") == 832,
                "Размер окна",
            )
            frames += 1
            if stage == "scan":
                require(p["capture"], "Нет визуального чтения")
                scans += 1
            elif stage not in ("review", "separator", "parsed"):
                steps.append("view." + stage)
        elif t == "driver":
            require(0 < p["x"] < 892 and 0 < p["y"] < 832, "Щелчок за пределами окна")
            if p["label"] not in ("Авто", "Точка с запятой"):
                steps.append("click." + p["label"])
            drivers += 1
        elif t == "selected":
            require(p == files["selected"] and scans >= 2, "Другое решение")
            steps.append(t)
        elif t == "proof":
            require(
                p["matched"] == 6
                and p["unclear"] == p["different"] == 0
                and 1 <= p["takes"] <= 2,
                "Не подтверждены цифры",
            )
            receipts.append(p)
            steps.append(t)
        elif t == "browser":
            require(
                isinstance(p["version"], str)
                and len(p["version"]) < 80
                and read(folder / "browser.png", 4 << 20).startswith(b"\x89PNG"),
                "Нет кадра браузера",
            )
            receipts.append(p)
            steps.append(t)
        elif t == "native" and pair_apps:
            from .office_native_client import verify_windows

            require(
                p == {"calc": [6, 0, 0], "writer": [6, 0, 0], "removed": True},
                "Не сверены оба окна",
            )
            apps = verify_windows(folder, files)
            steps.append(t)
        elif t == "interrupted" and pair_apps:
            require(
                apps and p["removed"] and type(p["ms"]) is int and 0 <= p["ms"] < 8000,
                "Прерывание двух окон",
            )
            apps["stop_ms"] = p["ms"]
            steps.append(t)
        elif t == "complete":
            require(
                p == {"sent": False, "reopened": True, "tamper_blocked": True},
                "Итог проверки",
            )
            steps.append(t)
        else:
            require(t in ("drop", "scroll"), "Лишняя операция")
    require(not require_browser or len(receipts) == 2, "Браузер пропущен")
    expected = [
        "view.start",
        "view.listing",
        "click." + FILE,
        "view.picked",
        "click.Например, «Сверь выручку и возвраты»",
        "view.command",
        "click.Открыть и сверить по окну",
        "view.selection",
        "selected",
        "click.Сохранить новый XLSX",
        "view.book",
        "click.Проверить отчёт Word",
        "view.word",
        "click.Сохранить отчёт DOCX",
        "view.saved",
    ]
    if direct == "transfer":
        from .office_pair_transfer import prelude

        expected[:8] = prelude()
    elif direct:
        expected[:8] = [
            "view.start",
            "view.single",
            *(
                ["click.Справочно", "view.tabs", "click.Расходы", "view.charges"]
                if direct in ("xlsx", "columns")
                else []
            ),
            "click.Сверь заказы и сумму без объёма",
            "view.command",
            "click.Выбрать по окну",
            "view.selection",
            "click.Отдельная папка с отменой",
            "view.separate",
            "click.Отдельная папка с отменой",
            "view.plain",
            "click.Отдельная папка с отменой",
            "view.batch",
        ]
    speech = {}
    if direct == "columns":
        from .office_columns import audit

        speech = audit(folder, log)
        expected[6:7] = [
            "view.listed",
            "click.Назвать столбцы",
            "view.armed",
            "view.absent",
            "view.listed",
            "click.Назвать столбцы",
            "view.armed",
            "view.ranking",
            "click.Очистить фразу",
            "view.cleared",
            "view.listed",
            "click.Назвать столбцы",
            "view.armed",
        ]
    if receipts:
        expected += [
            "click.Проверить цифры в браузере",
            "view.checked",
            "proof",
            "click.Открыть в браузере",
            "view.browser",
            "browser",
        ]
    expected += [
        "click.К письму и книге",
        "view.back",
        "click.Подготовить письмо",
        "view.draft",
        "click.Приложить отчёт Word к сводке",
        "view.attached",
        "click.Сохранить черновик EML",
        "view.written",
        "click.Сверить оба вложения",
        "view.reviewed",
        *(
            ["click.Сравнить в LibreOffice", "view.opening", "view.compared", "native"]
            if pair_apps
            else []
        ),
        "click.Отменить сохранение",
        "view.ask",
        "click.Подтвердить перенос",
        "view.archived",
        "click.Вернуть результат",
        "view.ask",
        "click.Подтвердить перенос",
        "view.restored",
        "view.closed",
        "view.reopened",
        *(
            [
                "click.Сравнить в LibreOffice",
                "view.interrupt",
                "click.Остановить    F9",
                "view.stopped",
                "interrupted",
            ]
            if pair_apps
            else []
        ),
        "view.refused",
        "complete",
    ]
    require(steps == expected, "Не подтверждён порядок")
    return {
        "seed": seed,
        **({"direct": direct} if direct else {}),
        **({"speech": speech} if speech else {}),
        **({"native": apps} if apps else {}),
        "files": files,
        "ms": last,
        "transport": log["transport"],
        "frames": frames,
        "clicks": drivers,
        "ocr": scans,
        "browser": receipts,
        "reopened": True,
        "tamper_blocked": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", type=int)
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--browser", action="store_true")
    parser.add_argument("--direct", choices=("csv", "xlsx"))
    args = parser.parse_args()
    if args.prepare is not None:
        prepare(args.folder, args.prepare, args.direct)
    else:
        report = verify(args.folder, args.browser, args.direct)
        with (args.folder / "verified.json").open("x", encoding="utf8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(report["frames"], report["clicks"], report["ms"])
