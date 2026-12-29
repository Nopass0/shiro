"""Подготовить и независимо проверить пять сценариев сверки двух копий."""

import argparse
import csv
import hashlib
import io
import itertools
import json
import zipfile
from collections import Counter
from decimal import Decimal as D
from email import policy
from email.parser import BytesParser
from pathlib import Path

from PIL import Image

from shira.deskwork.office import Formula, read_book, workbook

SOURCE = ("Учёт операций.csv", "Регистрация.xlsx")
OUT = "Сверка Shiro"
BOOK = "Сопоставление 01.xlsx"
MESSAGE = "Черновик сверки 01.eml"
PROFILES = ("balanced", "duplicates", "clean", "choices", "blocked")
SECRET = "Примечание только для учёта"
STATES = (
    "Совпало",
    "Разные значения",
    "Только в первой",
    "Только во второй",
    "Дубликат",
    "Нет ключа",
    "Нет числа",
)
HEAD = [
    "Ключ",
    "Статус",
    "Строка в первой",
    "Строка во второй",
    "Первая",
    "Вторая",
    "Разница",
]


def files(profile):
    """Чётко различимые случаи, в том числе равенство итогов при двух ошибках."""
    left = [
        ("ОП-001", "1 250,50"),
        ("ОП-002", "−45,50"),
        ("ОП-003", "920,00"),
        ("ОП-004", "100,00"),
    ]
    right = [
        ("ОП-004", 100),
        ("ОП-002", D("-45.50")),
        ("ОП-003", 920),
        ("ОП-001", D("1250.50")),
    ]
    old = "2 225,00"
    if profile == "balanced":
        right[0] = ("ОП-004", 175)
        right[2] = ("ОП-003", 845)
    elif profile == "duplicates":
        left += [("ОП-004", "100,00"), ("ОП-005", "−3,00"), ("", "12,00")]
        right = [
            ("ОП-007", 10),
            ("ОП-002", None),
            ("ОП-004", 100),
            ("ОП-001", D("1250.50")),
        ]
        old = "2 334,00"
    elif profile == "choices":
        left = [("00091", "13"), ("00092", "7"), ("00093", "35"), ("00094", "40")]
        right = [("00094", 37), ("00092", 7), ("00093", 35), ("00091", 13)]
        old = "95"
    elif profile not in {"clean", "blocked"}:
        raise ValueError(profile)
    label = "Количество" if profile == "choices" else "Оплата, ₽"
    right_label = {"choices": "Количество, шт.", "blocked": "Сумма, $"}.get(
        profile, "Сумма, руб."
    )
    csv_file = io.StringIO(newline="")
    writer = csv.writer(csv_file, delimiter=";")
    writer.writerow(["Номер", label, "Комментарий"])
    for key, amount in left:
        writer.writerow([key, amount, SECRET])
    writer.writerow(["Итого", old, ""])
    records = [[right_label, "Служебное поле", "Код операции"]]
    records.extend([[amount, SECRET, k] for k, amount in right])
    if profile != "duplicates":
        records.append(
            [
                Formula(
                    "SUM(A2:A5)", D("92.00" if profile == "choices" else "2225.00")
                ),
                "Итого",
                None,
            ]
        )
    pages = {"Обложка": [["Учебный отчёт"]]} if profile == "choices" else {}
    pages["Выдачи" if profile == "choices" else "Реестр"] = records
    return csv_file.getvalue().encode(), pages


def prepare(folder):
    folder.mkdir(parents=True)
    for profile in PROFILES:
        root = folder / profile
        root.mkdir()
        original, sheets = files(profile)
        (root / SOURCE[0]).write_bytes(original)
        (root / SOURCE[1]).write_bytes(workbook(sheets))


def check(ok, note):
    if not ok:
        raise ValueError(note)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def expected(profile):
    # Отдельная разметка совпадений по НОМЕРАМ строк. Ни сопоставитель,
    # ни предложенные им ключи и предсказания здесь не используются.
    if profile == "duplicates":
        return [
            (2, 4, None),
            (2, 7, None),
            (6, 3, 3),
            (3, None, 2),
            (4, 5, None),
            (4, 6, None),
            (4, None, 4),
            (5, 8, None),
            (0, 2, 5),
        ]
    if profile == "choices":
        return [(1, 5, 2), (0, 2, 5), (0, 3, 3), (0, 4, 4)]
    if profile == "balanced":
        return [(1, 4, 4), (1, 5, 2), (0, 2, 5), (0, 3, 3)]
    if profile == "clean":
        return [(0, 2, 5), (0, 3, 3), (0, 4, 4), (0, 5, 2)]
    raise ValueError(profile)


def audit_raw(raw):
    # Проверяем содержимое каждого элемента, включая описание документа.
    result = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for file in z.infolist():
            check(
                file.filename.endswith((".rels", ".xml"))
                and not file.filename.startswith("docProps/"),
                "Лишняя часть в книге",
            )
            contents = z.read(file).decode()
            check(
                'TargetMode="External"' not in contents
                and "<f>" not in contents
                and "<f " not in contents,
                "Обнаружена связь или формула",
            )
            check(SECRET not in contents, "Комментарий попал в результат")
            result[file.filename] = contents
    return result


def products(folder, profile, source, rebuilt):
    check(not any(folder.glob("*.eml")), "Письмо за пределами папки")
    root = folder / OUT
    if profile == "blocked":
        check(not root.exists(), "При разных валютах не должно быть записи")
        return {"refused": True}
    fresh = profile != "clean"
    check(
        {f.name for f in root.iterdir()} == {BOOK} | ({MESSAGE} if fresh else set()),
        "Лишний файл или потеря результата",
    )
    raw = (root / BOOK).read_bytes()
    audit_raw(raw)
    book = read_book(raw)
    check(list(book) == ["Итоги", "Сверка"], "Неверный набор листов")
    original = list(csv.reader(io.StringIO(source.decode()), delimiter=";"))
    values = lambda s: D(s.replace(" ", "").replace("−", "-").replace(",", "."))
    left = {
        i: (row[0] or None, values(row[1])) for i, row in enumerate(original[1:-1], 2)
    }
    right_rows = rebuilt[list(rebuilt)[-1]]
    end = -1 if profile != "duplicates" else None
    right = {i: (row[2], row[0]) for i, row in enumerate(right_rows[1:end], 2)}
    lines = expected(profile)
    counts = Counter(k for k, _, _ in lines)
    check(
        sorted(i for _, i, _ in lines if i) == list(left)
        and sorted(j for _, _, j in lines if j) == list(right),
        "Ошибочна контрольная разметка",
    )
    rows = [HEAD]
    for state, i, j in lines:
        x = left[i][1] if i else None
        y = right[j][1] if j else None
        gap = y - x if state <= 1 else None
        key = left[i][0] if i else right[j][0]
        rows.append([key, STATES[state], i, j, x, y, gap])
    check(
        book["Сверка"][0] == HEAD
        and Counter(map(tuple, book["Сверка"][1:])) == Counter(map(tuple, rows[1:])),
        "Не совпали номера, ключи, типы или разница",
    )
    one = sum(x for _, x in left.values())
    two = None if profile == "duplicates" else sum(y for _, y in right.values())
    difference = two - one if two is not None else None
    check(
        one == values(original[-1][1])
        and (two is None or two == right_rows[-1][0].value),
        "Контрольные итоги недействительны",
    )
    expected_totals = [
        "шт" if profile == "choices" else "₽",
        len(left),
        len(right),
        *[counts[i] for i in range(7)],
        one,
        two,
        difference,
        one,
        two,
        0,
        None if two is None else 0,
    ]
    check(
        [row[1] for row in book["Итоги"][1:]] == expected_totals,
        "Не совпала итоговая страница",
    )
    result = {
        "refused": False,
        "detail_rows": len(lines),
        "equal": counts[0],
        "review": len(lines) - counts[0],
        "total_first": str(one),
        "total_second": None if two is None else str(two),
        "gap": None if difference is None else str(difference),
        "book": sha(raw),
    }
    if fresh:
        data = (root / MESSAGE).read_bytes()
        letter = BytesParser(policy=policy.default).parsebytes(data)
        check(
            not letter.defects
            and {h.lower() for h in letter}
            == {"x-unsent", "subject", "mime-version", "content-type"}
            and letter["X-Unsent"] == "1"
            and letter["Subject"] == "Расхождения между двумя выгрузками",
            "Адресат или лишние поля письма",
        )
        parts = list(letter.iter_parts())
        check(
            len(parts) == 2
            and parts[0].get_content_type() == "text/plain"
            and parts[1].get_filename() == "Сверка.xlsx",
            "Неожиданный состав письма",
        )
        body = parts[0].get_content().replace("\r\n", "\n")
        reasons = [[STATES[i], counts[i]] for i in range(1, 7) if counts[i]]
        text = "\n".join(f"{state} — {count}." for state, count in reasons)
        check(
            body
            == "Здравствуйте!\n\nПрошу проверить расхождения между двумя выгрузками.\n"
            + text
            + "\n\nВо вложении — число записей по каждой причине. Исходные строки остаются у меня.",
            "Не указан состав расхождений",
        )
        attachment = parts[1].get_payload(decode=True)
        audit = audit_raw(attachment)
        wanted = {"Сверка": [["Что проверить", "Число записей"], *reasons]}
        check(
            read_book(attachment) == wanted and audit == audit_raw(workbook(wanted)),
            "Вложение не совпадает с обезличенной сводкой",
        )
        result.update(
            {"draft": sha(data), "attachment": sha(attachment), "recipients": 0}
        )
    return result


def trace(root, profile):
    record = json.loads((root / "route.json").read_bytes())
    rows = record["events"]
    check(
        rows[-1]["kind"] == "verified"
        and rows[-1]["detail"] == {"profile": profile, "originals_unchanged": True},
        "Нет отметки проверки",
    )
    check(
        all(a["ms"] <= b["ms"] for a, b in itertools.pairwise(rows)),
        "Немонотонное время",
    )
    check(
        [r["detail"] for r in rows if r["kind"] == "drop"] == list(SOURCE),
        "Проверялся другой источник",
    )
    clicks = ["Сравнить два файла"]
    stages = ["overview", "open", "account"]
    if profile == "choices":
        clicks += [
            "Обложка",
            "Выдачи",
            "Проверил единицы измерения. Оба столбца используют одинаковый масштаб.",
        ]
        stages += ["ledger", "tabs", "table", "accepted"]
    else:
        clicks += ["Авто", "Точка с запятой"]
        stages += ["delimiters", "parsed", "ledger"]
    if profile != "blocked":
        clicks += ["Сравнить строки", "Сохранить сопоставление"]
        stages += ["comparison", "created"]
        if profile != "clean":
            clicks += ["Подготовить письмо", "Сохранить черновик EML"]
            stages += ["draft", "written"]
    pairs = [r["detail"] for r in rows if r["kind"] == "driver"]
    check(
        [r["label"] for r in pairs] == clicks
        and all(0 <= r["x"] < 1120 and 0 <= r["y"] < 870 for r in pairs),
        "Не совпал маршрут",
    )
    frames = [r for r in rows if r["kind"] == "frame"]
    check([r["detail"]["stage"] for r in frames] == stages, "Не совпали снимки")
    check(len(frames) + len(pairs) + 3 == len(rows), "В журнале есть ещё действия")
    stream = hashlib.sha256()
    for row in frames:
        name = row["detail"]["file"]
        check(
            name == f"{rows.index(row):02}-{row['detail']['stage']}.png",
            "Снимок отсутствует",
        )
        raw = (root / name).read_bytes()
        stream.update(raw)
        with Image.open(io.BytesIO(raw)) as f:
            check(f.size == (1120, 870), "Другой размер окна")
            f.verify()
    check(len(list(root.glob("*.png"))) == len(frames), "Лишние снимки")
    if record["transport"].startswith("Win32"):
        check(
            record["wm_printclient"] + record["print_window"] == len(frames),
            "Не все снимки из окна",
        )
    return {
        "transport": record["transport"],
        "presses": len(pairs),
        "frames": len(frames),
        "elapsed_ms": rows[-1]["ms"],
        "images": stream.hexdigest(),
    }


def verify(folder):
    cases = {}
    for profile in PROFILES:
        base = folder / profile
        observation = trace(base, profile)
        source, pages = files(profile)
        original, book = [(base / f).read_bytes() for f in SOURCE]
        check(source == original and pages == read_book(book), "Выгрузки не совпали")
        with (
            zipfile.ZipFile(io.BytesIO(book)) as seen,
            zipfile.ZipFile(io.BytesIO(workbook(pages))) as wanted,
        ):
            check(
                seen.namelist() == wanted.namelist()
                and all(seen.read(n) == wanted.read(n) for n in wanted.namelist()),
                "Изменено содержимое книги",
            )
        observation.update({"csv_sha256": sha(original), "xlsx_sha256": sha(book)})
        observation.update(products(base, profile, source, pages))
        cases[profile] = observation
    counts = {
        k: sum(row.get(k, 0) for row in cases.values())
        for k in (
            "presses",
            "frames",
            "elapsed_ms",
            "detail_rows",
            "equal",
            "review",
            "refused",
            "recipients",
        )
    }
    counts.update(
        {k: sum(k in row for row in cases.values()) for k in ("book", "draft")}
    )
    return {"totals": counts, "cases": cases}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.prepare:
        prepare(args.folder)
    else:
        result = verify(args.folder)
        with (args.out or args.folder / "verified.json").open(
            "x", encoding="utf8"
        ) as f:
            print(json.dumps(result, indent=2, ensure_ascii=False), file=f)
        print(result["totals"])
