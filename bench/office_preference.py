"""Две пары новых выгрузок и смена единиц. Проверяем выходные книги вне клиента."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from random import Random

from PIL import Image

from bench.office_match_verify import request
from shira.deskwork.office import read_book, workbook

FILES = (
    "Учёт.csv",
    "Подтверждение.xlsx",
    "Второй день.csv",
    "Зачисления.xlsx",
    "В другой валюте.xlsx",
)
SEED = 7698574


def digest(content):
    return hashlib.sha256(content).hexdigest()


def table_csv(rows):
    out = io.StringIO()
    csv.writer(out, delimiter=";").writerows(rows)
    return out.getvalue().encode("utf-8")


def sample(seed):
    rng = Random(seed)
    # Первая пара позволяет проверить два осмысленных разных выбора.
    # Обе числовые серии согласуются, человек выбирает выручку без изменения цен.
    tables = [
        [["Заказ", "Цена ₽", "Выручка магазина ₽"]],
        [["Номер заявки", "Тариф ₽", "Поступило ₽"]],
        [["Выручка магазина, руб.", "Цена товара ₽", "№ заказа"]],
        [["Заявка №", "За единицу ₽", "Получено ₽"]],
        [["Заявка №", "За единицу ₽", "Получено €"]],
    ]
    days = []
    for day in range(2):
        rows = []
        for i in range(13):
            code = f"{'Б' if day else 'А'}-{1000 + rng.randrange(8000)}-{i:02d}"
            price = rng.randint(300, 950)
            value = price * rng.randint(3, 10)
            diff = 0
            if i == 2:
                diff = -rng.randint(5, 49)
            elif i == 8:
                diff = rng.randint(75, 125)
            rows.append([code, price, value, value + diff])
            if not day:
                tables[0].append([code, price, value])
                tables[1].append([code, price, value + diff])
            else:
                tables[2].append([value, price, code])
                tables[3].append([code, price, value + diff])
                tables[4].append([code, price, value + diff])
        days.append(rows)
    for i in [1, 3, 4]:
        body = tables[i][1:]
        rng.shuffle(body)
        tables[i][1:] = body
    return [
        table_csv(t) if fname.endswith(".csv") else workbook({"Копия": t})
        for t, fname in zip(tables, FILES, strict=True)
    ], days


def setup(directory, seed):
    files, days = sample(seed)
    directory.mkdir(parents=True, exist_ok=False)
    for name, b in zip(FILES, files, strict=True):
        (directory / name).write_bytes(b)
    for i in [0, 2]:
        outcome = request(*files[i : i + 2])
        if outcome.get("suggestion") is not None or "однозначно" not in outcome.get(
            "error", ""
        ):
            raise RuntimeError("Для обучения нужна неоднозначность по строкам.")
    info = {
        "seed": seed,
        "days": days,
        "inputs": {k: digest(v) for k, v in zip(FILES, files, strict=True)},
    }
    (directory / "source.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def expected(day):
    prices = sum(r[1] for r in day)
    left = sum(r[2] for r in day)
    right = sum(r[3] for r in day)
    return {
        "sum_a": left,
        "sum_b": right,
        "delta": right - left,
        "prices": prices,
        "changed": sum(r[2] != r[3] for r in day),
    }


def check(test, label):
    if not test:
        raise ValueError(label)


def restore(directory, names, factory):
    info = json.loads((directory / "source.json").read_bytes())
    seed = info["seed"]
    check(type(seed) is int and 1_000_000 <= seed < 990_000_000, "Начальное значение")
    files, days = factory(seed)
    check(days == info["days"], "Источник чисел")
    for name, blob in zip(names, files, strict=True):
        raw = (directory / name).read_bytes()
        check(digest(raw) == info["inputs"][name], "Изменён исходный файл")
        if name.endswith(".csv"):
            check(blob == raw, "Изменено содержание CSV")
        else:
            check(read_book(blob) == read_book(raw), "Изменено содержание XLSX")
    return info, files, days


def check_book(directory, day, other):
    result = directory / "Сверка Shiro"
    check(
        [f.name for f in result.iterdir()] == ["Сопоставление 01.xlsx"],
        "Нужна ровно одна локальная книга",
    )
    book = (result / "Сопоставление 01.xlsx").read_bytes()
    data = read_book(book)
    check(list(data) == ["Итоги", "Сверка"], "Проверено число и порядок листов")
    totals = expected(day)
    check(
        data["Итоги"]
        == [
            ["Проверка", "Значение"],
            ["Единица", "₽"],
            ["Строк в первой", 13],
            ["Строк во второй", 13],
            ["Совпало", 11],
            ["Разные значения", 2],
            ["Только в первой", 0],
            ["Только во второй", 0],
            ["Дубликат", 0],
            ["Нет ключа", 0],
            ["Нет числа", 0],
            ["Первая по строкам", totals["sum_a"]],
            ["Вторая по строкам", totals["sum_b"]],
            ["Вторая минус первая", totals["delta"]],
            ["Первая по прежнему итогу", None],
            ["Вторая по прежнему итогу", None],
            ["Отклонение первой", None],
            ["Отклонение второй", None],
        ],
        "Неверный лист итогов",
    )
    source = read_book(other)["Копия"]
    positions = {r[0]: i for i, r in enumerate(source[1:], start=2)}
    matching = [
        [
            "Ключ",
            "Статус",
            "Строка в первой",
            "Строка во второй",
            "Первая",
            "Вторая",
            "Разница",
        ]
    ]
    expected_rows = []
    for index, (code, _, v, w) in enumerate(day, start=2):
        expected_rows.append(
            [
                code,
                "Совпало" if v == w else "Разные значения",
                index,
                positions[code],
                v,
                w,
                w - v,
            ]
        )
    expected_rows.sort(key=lambda row: row[1] == "Совпало")
    matching.extend(expected_rows)
    check(data["Сверка"] == matching, "Неверная или отсутствующая строка")
    return totals, len(expected_rows), digest(book)


def read_trace(directory, windows):
    route = json.loads((directory / "route.json").read_bytes())
    check([route["width"], route["height"]] == [892, 832], "Размер окна")
    events = route["events"]
    actions = [e["detail"] for e in events if e["kind"] == "driver"]
    stages = [e["detail"]["stage"] for e in events if e["kind"] == "frame"]
    check(
        events[-1]["kind"] == "verified"
        and events[-1]["detail"]
        == {"originals_unchanged": True, "folder_files": 1, "sent": False},
        "Не подтверждены неизменность источников и отсутствие отправки",
    )
    if windows:
        check(
            route["transport"].startswith("Win32")
            and route["wm_printclient"] + route["print_window"] == len(stages),
            "Нужны снимки настоящего окна",
        )
    last = 0
    frames_hash = hashlib.sha256()
    times = {}
    allowed = {"frame", "driver", "drop", "pair", "scroll", "verified"}
    for i, e in enumerate(events):
        check(
            e["kind"] in allowed and e["ms"] >= last,
            "Невозможно восстановить хронологию",
        )
        last = e["ms"]
        if e["kind"] == "frame":
            name = f"{i:02}-{e['detail']['stage']}.png"
            check(name == e["detail"]["file"], "Не совпал номер снимка")
            with Image.open(directory / name) as image:
                check(image.size == (892, 832), "Размер кадра")
                image.verify()
            frames_hash.update((directory / name).read_bytes())
            times[e["detail"]["stage"]] = last
        elif e["kind"] == "driver":
            times[e["detail"]["label"]] = last
        elif e["kind"] == "pair":
            times[e["detail"][1]] = last
    return route, events, actions, stages, times, frames_hash.hexdigest()


def verify(directory, windows=False):
    info, files, days = restore(directory, FILES, sample)
    totals, rows, book_sha256 = check_book(directory, days[1], files[3])
    route, events, actions, stages, times, images = read_trace(directory, windows)
    check(
        [e["label"] for e in actions]
        == [
            "Сравнить два файла",
            "Подобрать по данным",
            "Выбрать…",
            "Поступило ₽",
            "Выбрать…",
            "Выручка магазина ₽",
            "Сравнить строки",
            "Запомнить выбор",
            "Применить выбор",
            "Сравнить строки",
            "Сохранить сопоставление",
            "Забыть выбор",
            "К сравнению",
        ],
        "Подтверждения отличаются от ожидаемых",
    )
    check(
        all(0 <= e["x"] < 892 and 0 <= e["y"] < 832 for e in actions),
        "Щелчок за пределами окна",
    )
    check(
        [e["detail"] for e in events if e["kind"] == "drop"] == list(FILES[:2]),
        "Неверная исходная пара",
    )
    check(
        [e["detail"] for e in events if e["kind"] == "pair"]
        == [[FILES[2], FILES[i]] for i in (4, 3)],
        "Неверная смена файлов",
    )
    check(
        [s for s in stages if s != "review"]
        == [
            "overview",
            "pair",
            "left",
            "right",
            "declined",
            "menu-receipt",
            "receipt",
            "menu-revenue",
            "revenue",
            "first",
            "learning",
            "learned",
            "currency",
            "proposed",
            "applied",
            "compared",
            "saved",
            "forgotten",
            "again",
        ],
        "Маршрут оказался другим",
    )
    return {
        "seed": info["seed"],
        "client": route["transport"],
        "frames": len(stages),
        "presses": len(actions),
        "total_ms": events[-1]["ms"],
        "learn_to_frame_ms": times["learned"] - times["Запомнить выбор"],
        "reload_to_frame_ms": times["proposed"] - times[FILES[3]],
        "apply_to_frame_ms": times["applied"] - times["Применить выбор"],
        "compare_to_frame_ms": times["compared"] - times["Сравнить строки"],
        "save_to_frame_ms": times["saved"] - times["Сохранить сопоставление"],
        "source_sha256": info["inputs"],
        "images_sha256": images,
        "book_sha256": book_sha256,
        "first": expected(days[0]),
        "second": totals,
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
