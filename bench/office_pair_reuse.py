"""Три смены. Пробуем объединить подтверждённые заголовки при смене программы."""

import argparse
import json
from pathlib import Path
from random import Random

from bench.office_preference import (
    check,
    check_book,
    digest,
    expected,
    read_trace,
    restore,
    table_csv,
)
from shira.deskwork.office import workbook

FILES = (
    "Кассы.csv",
    "Банк.xlsx",
    "Терминалы.csv",
    "Ведомость.xlsx",
    "Смена.csv",
    "Проверено.xlsx",
    "Валюта.xlsx",
    "Сводный.csv",
    "Два счёта.xlsx",
)
SEED = 9377432


def sample(seed):
    rng = Random(seed)
    headers = [
        ["Код кассы", "Возврат ₽", "Выручка по смене ₽"],
        ["Касса №", "Отменено ₽", "Сдано в банк ₽"],
        ["Код терминала", "Возврат ₽", "Итог сменного отчёта ₽"],
        ["Номер терминала", "Отменено ₽", "Принял банк ₽"],
        ["Выручка по смене ₽", "Возврат ₽", "Код кассы"],
        ["Номер терминала", "Принял банк ₽", "Отменено ₽"],
        ["Номер терминала", "Принял банк €", "Отменено ₽"],
        [
            "Код кассы",
            "Возврат ₽",
            "Выручка по смене ₽",
            "Код терминала",
            "Итог сменного отчёта ₽",
        ],
        ["Касса №", "Отменено ₽", "Сдано в банк ₽", "Номер терминала", "Принял банк ₽"],
    ]
    tables = [[h] for h in headers]
    days = []
    for n in range(3):
        day = []
        for i in range(13):
            code = f"С{n + 1}-{rng.randint(100, 997)}-{i:02}"
            other = rng.randint(10, 500)
            amount = rng.randint(600, 4500)
            delta = (
                -rng.randint(12, 25)
                if i == 0
                else rng.randint(47, 100)
                if i == 6
                else 0
            )
            value = amount + delta
            day.append([code, other, amount, value])
            if n < 2:
                tables[n * 2].append([code, other, amount])
                tables[n * 2 + 1].append([code, other, value])
            else:
                tables[4].append([amount, other, code])
                tables[5].append([code, value, other])
                tables[6].append([code, value, other])
                tables[7].append([code, other, amount, f"П-{code}", amount + 400])
                tables[8].append([code, other, value, f"П-{code}", value - 200])
        days.append(day)
    for i in (1, 3, 5, 6, 8):
        body = tables[i][1:]
        rng.shuffle(body)
        tables[i][1:] = body
    return [
        table_csv(t) if filename.endswith(".csv") else workbook({"Копия": t})
        for t, filename in zip(tables, FILES, strict=True)
    ], days


def setup(directory, seed):
    files, days = sample(seed)
    directory.mkdir(parents=True, exist_ok=False)
    for name, blob in zip(FILES, files, strict=True):
        (directory / name).write_bytes(blob)
    source = {
        "seed": seed,
        "days": days,
        "inputs": {n: digest(b) for n, b in zip(FILES, files, strict=True)},
    }
    (directory / "source.json").write_text(
        json.dumps(source, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def verify(directory, windows=False):
    info, files, days = restore(directory, FILES, sample)
    _, rows, book_sha256 = check_book(directory, days[2], files[5])
    route, events, actions, stages, times, images = read_trace(directory, windows)
    check(
        [e["label"] for e in actions]
        == [
            "Сравнить два файла",
            "Выбрать…",
            "Сдано в банк ₽",
            "Выбрать…",
            "Выручка по смене ₽",
            "Сравнить строки",
            "Запомнить выбор",
            "Выбрать…",
            "Принял банк ₽",
            "Выбрать…",
            "Итог сменного отчёта ₽",
            "Сравнить строки",
            "Запомнить второй вариант",
            "Да, выбрать эти поля",
            "Сравнить строки",
            "Сохранить сопоставление",
            "Забыть выбор",
            "К сравнению",
        ],
        "Неверная последовательность подтверждений",
    )
    check(
        all(0 <= e["x"] < 892 and 0 <= e["y"] < 832 for e in actions),
        "Нажатие за пределами окна",
    )
    check(
        [e["detail"] for e in events if e["kind"] in {"drop", "pair"}]
        == [
            [FILES[i], FILES[j]]
            for i, j in [(0, 1), (2, 3), (0, 1), (7, 8), (4, 6), (4, 5)]
        ],
        "Неверная последовательность копий",
    )
    check(
        [s for s in stages if s != "review"]
        == [
            "overview",
            "pair",
            "day1",
            "menu-bank",
            "bank",
            "menu-turnover",
            "turnover",
            "first",
            "learn1",
            "learned1",
            "day2",
            "menu-received",
            "received",
            "menu-summary",
            "summary",
            "second",
            "learn2",
            "learned2",
            "retained",
            "conflict",
            "currency",
            "proposed",
            "applied",
            "compared",
            "saved",
            "forgotten",
            "again",
        ],
        "Не совпала последовательность кадров",
    )
    for before, action, after in [
        ("learn1", "Запомнить выбор", "learned1"),
        ("learn2", "Запомнить второй вариант", "learned2"),
        ("proposed", "Да, выбрать эти поля", "applied"),
        ("applied", "Сравнить строки", "compared"),
        ("compared", "Сохранить сопоставление", "saved"),
        ("saved", "Забыть выбор", "forgotten"),
    ]:
        check(
            times[before] <= times[action] <= times[after],
            "Нет отдельного подтверждения",
        )

    def shift(day):
        totals = expected(day)
        totals["returns"] = totals.pop("prices")
        return totals

    return {
        "seed": info["seed"],
        "client": route["transport"],
        "frames": len(stages),
        "presses": len(actions),
        "total_ms": events[-1]["ms"],
        "learn1_ms": times["learned1"] - times["Запомнить выбор"],
        "learn2_ms": times["learned2"] - times["Запомнить второй вариант"],
        "reload_ms": times["proposed"] - times[FILES[5]],
        "apply_ms": times["applied"] - times["Да, выбрать эти поля"],
        "compare_ms": times["compared"] - times["Сравнить строки"],
        "save_ms": times["saved"] - times["Сохранить сопоставление"],
        "source_sha256": info["inputs"],
        "images_sha256": images,
        "book_sha256": book_sha256,
        "first": shift(days[0]),
        "second": shift(days[1]),
        "third": shift(days[2]),
        "rows": rows,
        "files_written": 1,
        "mails_sent": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--windows", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.prepare:
        setup(args.folder, args.seed)
    else:
        value = verify(args.folder, args.windows)
        (args.folder / "verified.json").write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print({k: v for k, v in value.items() if not k.endswith("sha256")})
