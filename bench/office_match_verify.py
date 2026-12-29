"""Проверить, как клиент запрашивает подсказку без нажатий на сами поля."""

import argparse
import base64
import hashlib
import json
from decimal import Decimal
from email import policy
from email.parser import BytesParser
from pathlib import Path

from PIL import Image

from bench.office_pair_verify import (
    BOOK,
    HEAD,
    MESSAGE,
    OUT,
    STATES,
    audit_raw,
    check,
    sha,
)
from integrations.office.matching import WEIGHTS
from integrations.office.reconcile import process
from shira.deskwork.office import read_book, workbook

FIRST = "Приёмка.csv"
SECOND = "Контроль.xlsx"
CASES = ("reordered", "ambiguous")
CONFIRM = "Проверил единицы измерения. Оба столбца используют одинаковый масштаб."
SHA = "8210256cd4f43d07eea9c3b1fb9aab94ed6dbe624e4ec2762556c413fd60b1b5"


def inputs(case):
    left = [["Группа", "Пломба", "Приход"]]
    right = [["По факту", "Пакет", "Станция"]]
    for i in range(10):
        left.append(["Сектор " + str(i % 3), f"Ф-{i:04}", str(i * 3 + 4)])
    for i in reversed(range(10)):
        right.append([i * 3 + 4 if i != 5 else 1, f"Ф-{i:04}", "Точка " + str(i % 2)])
    if case == "ambiguous":
        for table, index in [(left, 2), (right, 0)]:
            table[0].append("Отметка")
            for row in table[1:]:
                row.append(row[index])
    csv = "".join(";".join(row) + "\r\n" for row in left).encode()
    return csv, {"Выгрузка": right}


def setup(parent):
    parent.mkdir(parents=True)
    for case in CASES:
        d = parent / case
        d.mkdir()
        csv, book = inputs(case)
        (d / FIRST).write_bytes(csv)
        (d / SECOND).write_bytes(workbook(book))


def request(csv, book):
    files = [
        {
            "kind": kind,
            "data": base64.b64encode(raw).decode(),
            "sheet": 0,
            "encoding": "auto",
            "separator": "auto",
        }
        for kind, raw in [("csv", csv), ("xlsx", book)]
    ]
    return process(
        json.dumps(
            {"files": files, "mapping": "suggest", "confirm_unit": False}
        ).encode()
    )


def route(folder, case):
    data = json.loads((folder / "route.json").read_bytes())
    events = data["events"]
    names = ["Сравнить два файла", "Подобрать по данным"]
    stages = ["overview", "open", "first", "second", "chosen"]
    if case == "reordered":
        names += [
            CONFIRM,
            "Сравнить строки",
            "Сохранить сопоставление",
            "Подготовить письмо",
            "Сохранить черновик EML",
        ]
        stages += ["approved", "compared", "book", "preview", "complete"]
    pressed = [e["detail"] for e in events if e["kind"] == "driver"]
    check(
        [p["label"] for p in pressed] == names
        and all(0 <= p["x"] < 1120 and 0 <= p["y"] < 870 for p in pressed),
        "Кнопки отличаются от согласованных подтверждений",
    )
    check(
        [e["detail"] for e in events if e["kind"] == "drop"] == [FIRST, SECOND],
        "Сменились входные файлы",
    )
    frames = [e for e in events if e["kind"] == "frame"]
    check([e["detail"]["stage"] for e in frames] == stages, "Неверный набор снимков")
    check(
        len(frames) + len(pressed) + 3 == len(events)
        and events[-1]["kind"] == "checked"
        and events[-1]["detail"] == {"originals_unchanged": True, "case": case},
        "Дополнительные действия или нет проверки",
    )
    last = 0
    checks = hashlib.sha256()
    for i, e in enumerate(events):
        check(e["ms"] >= last, "Отметки времени изменились")
        last = e["ms"]
        if e["kind"] == "frame":
            name = f"{i:02}-{e['detail']['stage']}.png"
            check(name == e["detail"]["file"], "Не тот снимок")
            with Image.open(folder / name) as im:
                check(im.size == (1120, 870), "Размер снимка изменился")
                im.verify()
            checks.update((folder / name).read_bytes())
    if data["transport"].startswith("Win32"):
        check(
            data["wm_printclient"] + data["print_window"] == len(frames),
            "Не все снимки подтверждены",
        )
    chosen = frames[4]
    start = next(
        e["ms"]
        for e in events
        if e["kind"] == "driver" and e["detail"]["label"] == names[1]
    )
    return {
        "ms": last,
        "suggestion_to_frame_ms": chosen["ms"] - start,
        "transport": data["transport"],
        "presses": len(pressed),
        "frames": len(frames),
        "images": checks.hexdigest(),
    }


def verify(parent):
    check(
        sha(WEIGHTS.read_bytes()) == SHA,
        "Нужна версия модели, использованная при проверке",
    )
    output = {"weights_sha256": SHA}
    for case in CASES:
        local = parent / case
        result = route(local, case)
        original, pages = inputs(case)
        csv = (local / FIRST).read_bytes()
        raw = (local / SECOND).read_bytes()
        check(original == csv and pages == read_book(raw), "Подмена исходных данных")
        suggestion = request(csv, raw)
        result.update({"csv": sha(csv), "xlsx": sha(raw)})
        folder = local / OUT
        if case == "ambiguous":
            check(
                not suggestion["ok"]
                and "однозначно" in suggestion["error"]
                and not folder.exists(),
                "Лишнее действие при неоднозначности",
            )
            result["declined"] = True
        else:
            check(
                suggestion["ok"]
                and suggestion["comparison"] is None
                and suggestion["suggestion"] == [[1, 2], [1, 0]],
                "Неверный выбор сети",
            )
            check(
                all(
                    item["suggest_key"] is None and item["suggest_value"] is None
                    for item in suggestion["files"]
                ),
                "Подходит обычный словарь",
            )
            check(
                {item.name for item in folder.iterdir()} == {BOOK, MESSAGE},
                "Файлы неверны",
            )
            table = (folder / BOOK).read_bytes()
            verified = read_book(table)
            meta = verified["Итоги"]
            check(
                [r[1] for r in meta[1:]]
                == [
                    "Задана пользователем",
                    10,
                    10,
                    9,
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    175,
                    157,
                    -18,
                    None,
                    None,
                    None,
                    None,
                ],
                "Разница не сошлась",
            )
            detail = verified["Сверка"]
            expected = [HEAD]
            for i in [5, 0, 1, 2, 3, 4, 6, 7, 8, 9]:
                k = Decimal(i * 3 + 4)
                expected.append(
                    [
                        f"Ф-{i:04}",
                        STATES[int(i == 5)],
                        i + 2,
                        11 - i,
                        k,
                        1 if i == 5 else k,
                        -18 if i == 5 else 0,
                    ]
                )
            check(detail == expected, "Не сошлись отдельные ключи и значения")
            eml = (folder / MESSAGE).read_bytes()
            mail = BytesParser(policy=policy.default).parsebytes(eml)
            check(
                {h.lower() for h in mail}
                == {"x-unsent", "subject", "mime-version", "content-type"}
                and mail["X-Unsent"] == "1",
                "Посторонний заголовок письма",
            )
            parts = list(mail.iter_parts())
            check(
                len(parts) == 2 and parts[1].get_filename() == "Сверка.xlsx",
                "Состав письма изменён",
            )
            text = parts[0].get_content().replace("\r\n", "\n")
            check(
                text
                == "Здравствуйте!\n\nПрошу проверить расхождения между двумя выгрузками.\nРазные значения — 1.\n\nВо вложении — число записей по каждой причине. Исходные строки остаются у меня.",
                "В письме есть лишние сведения",
            )
            sheet = parts[1].get_payload(decode=True)
            audit = {
                "Сверка": [["Что проверить", "Число записей"], ["Разные значения", 1]]
            }
            check(audit_raw(sheet) == audit_raw(workbook(audit)), "Неверная сводка")
            result.update(
                {
                    "mapping": suggestion["suggestion"],
                    "records": 10,
                    "review": 1,
                    "gap": -18,
                    "recipients": 0,
                    "book": sha(table),
                    "letter": sha(eml),
                    "summary": sha(sheet),
                }
            )
        output[case] = result
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.prepare:
        setup(args.folder)
    else:
        report = verify(args.folder)
        with (args.out or args.folder / "verified.json").open(
            "x", encoding="utf8"
        ) as f:
            print(json.dumps(report, indent=2, ensure_ascii=False), file=f)
        print(
            "Проверены выбор, исправность книги, отсутствие получателя и отказ при равнозначных колонках."
        )
