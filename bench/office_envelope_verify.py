"""Независимый пересчёт для учебной цепочки Edge, клиент на Rust и локальное письмо.

Только тестовый каталог. Никакие вложения и ссылки не открываются приложениями.
"""

import argparse
import hashlib
import json
import re
import struct
from collections import Counter
from decimal import Decimal
from email import policy
from email.parser import BytesParser
from pathlib import Path

from bench.office_mail_verify import audit_bytes, check, ru, sha
from bench.office_web.records import BOOK, REPORT, create_case
from bench.office_web.verify import LABELS, ReadReport, sheet_values, truth
from shira.deskwork.office import read_book


class Files:
    """Повторная генерация исходных данных теста только в памяти."""

    def __init__(self):
        self.files = {}

    def write(self, area, name, data):
        self.files[area, name] = data

    def read(self, area, name):
        return self.files[area, name]


def frame(path, size, digest):
    raw = path.read_bytes()
    check(raw.startswith(b"\x89PNG\r\n\x1a\n"), "Неверная сигнатура снимка")
    check(struct.unpack(">II", raw[16:24]) == size, "Изменён размер снимка")
    digest.update(sha(raw).encode("ascii"))


def png_series(folder, record):
    data = record["events"]
    check(
        data[0]["kind"] == "edge" and data[-1]["kind"] == "checked",
        "Цепочка не завершена",
    )
    check(
        data[-1]["detail"]
        == {"selected": [1, 3], "source_unchanged": True, "embedded": True},
        "Проверка клиента не завершена",
    )
    check(
        [s["ms"] for s in data] == sorted(s["ms"] for s in data),
        "Нарушен порядок времени",
    )
    steps = [s["detail"] for s in data if s["kind"] == "frame"]
    drivers = [s["detail"]["label"] for s in data if s["kind"] == "driver"]
    captures = record["captures"]
    guided = data[1]["kind"] == "guided"
    if guided:
        question = "Сверь заказы, объём и сумму"
        actions = [
            "Открыть сводку",
            "Вернуться к выбору",
            "Объём",
            "Обучить на правке",
            "Снять отметки",
            "Выбрать по окну",
            "Применить правку",
            "Забыть правку",
        ]
        stages = [
            "scan",
            "scan",
            "initial",
            "document",
            "before",
            "corrected",
            "learned",
            "cleared",
            "scan",
            "scan",
            "suggested",
            "selected",
            "forgotten",
        ]
        check(captures == 4, "Нужны две полные пары снимков для повтора")
        sequence = [
            (s["kind"], s["detail"].get("stage", s["detail"].get("label")))
            for s in data
            if s["kind"] in ("frame", "driver")
        ]
        check(
            sequence[:3] == [("frame", v) for v in stages[:3]]
            and sequence[3:13]
            == [
                ("driver", actions[0]),
                ("frame", "document"),
                ("driver", actions[1]),
                ("frame", "before"),
                ("driver", "Объём"),
                ("frame", "corrected"),
                ("driver", "Обучить на правке"),
                ("frame", "learned"),
                ("driver", "Снять отметки"),
                ("frame", "cleared"),
            ]
            and sequence[13:21]
            == [
                ("driver", "Выбрать по окну"),
                ("frame", "scan"),
                ("frame", "scan"),
                ("frame", "suggested"),
                ("driver", "Применить правку"),
                ("frame", "selected"),
                ("driver", "Забыть правку"),
                ("frame", "forgotten"),
            ],
            "Нарушено чередование действий и кадров при обучении",
        )
    else:
        question = "Сверь заказы и сумму без объёма"
        actions = ["Сверить вложение", question, "Выбрать по окну"]
        stages = ["edge", "loaded", "prompt", *(["scan"] * captures), "selected"]
        check(
            2 <= captures <= 8 and captures % 2 == 0,
            "Ожидался контрольный просмотр после чтения",
        )
    check(
        drivers
        == [
            *actions,
            "Сохранить новый XLSX",
            "Подготовить письмо",
            "Сохранить черновик EML",
        ],
        "Нарушен порядок подтверждений",
    )
    check(
        [(s["kind"], s["detail"]) for s in data if s["kind"] in ("prompt", "guided")]
        == [("guided" if guided else "prompt", question)],
        "Изменён запрос",
    )
    check(
        [s["stage"] for s in steps] == [*stages, "saved", "draft", "finished"],
        "Этапы визуальной проверки",
    )
    if record["transport"].startswith("Win32"):
        check(
            record["print_window"] + record["wm_printclient"] == len(steps),
            "Пропущен Win32 снимок",
        )
    digest = hashlib.sha256()
    for n, event in enumerate(data):
        if event["kind"] == "frame":
            step = event["detail"]
            check(step["file"] == f"{n:02}-{step['stage']}.png", "Неверное имя кадра")
            check(step["capture"] == (step["stage"] == "scan"), "Признак снимка OCR")
            frame(folder / step["file"], (1120, 870), digest)
    return {
        **(
            {
                "guided": True,
                "learn_events": 1,
                "confirmed_suggestions": 1,
                "forget_events": 1,
            }
            if guided
            else {}
        ),
        "transport": record["transport"],
        "frames": len(steps),
        "ocr_captures": captures,
        "driver_presses": len(drivers),
        "frames_sha256": digest.hexdigest(),
        "prompt": question,
        "elapsed_ms": data[-1]["ms"],
    }


def browser(folder, proof, ticket):
    check(
        proof["ok"] and proof["reviewed"] and proof["download_verified"],
        "В браузере не завершена проверка",
    )
    check(
        proof["visible"] and not proof["trace_truncated"],
        "Пропущены кадры видимого браузера",
    )
    check(
        proof["checks"] == dict.fromkeys(LABELS, True),
        "Не все десять условий выполнены",
    )
    check(
        proof["injected_typo"] and proof["observed"]["correction"] == 1,
        "Не исправлена опечатка",
    )
    path = folder / "Кадры"
    stream = [
        json.loads(line) for line in (path / "actions.jsonl").read_bytes().splitlines()
    ]
    check(
        len(stream) == proof["frames_saved"] and 1 < len(stream) <= 101,
        "Неполная трасса действий",
    )
    check(stream[-1]["action"] == "stop", "Нет решения об остановке")
    check(
        Counter(row["action"] for row in stream[:-1]) == proof["actions"],
        "Расхождение действий с журналом",
    )
    digest = hashlib.sha256()
    for n, row in enumerate(stream, 1):
        check(row["image"] == f"{n:04}.png", "Имена кадров")
        if row["action"] in ("scroll", "click"):
            check(0 <= row["x"] < 1280 and 0 <= row["y"] < 800, "Выход за границу окна")
        frame(path / row["image"], (1280, 800), digest)
    times = ticket["steps_ms"]
    check(
        len(times) == len(stream) - 1
        and len(set(times)) == len(times)
        and times == sorted(times)
        and 0 < times[0] <= times[-1] <= ticket["elapsed_ms"],
        "Пропущены метки разрешений клиента",
    )
    return {
        "system": proof["system"],
        "browser": proof["browser"],
        "seed": proof["seed"],
        "frames": len(stream),
        "actions": proof["actions"],
        "checks": len(proof["checks"]),
        "corrected": proof["observed"]["correction"],
        "frames_sha256": digest.hexdigest(),
        "elapsed_ms": ticket["elapsed_ms"],
        "handoff_ms": ticket["handoff_ms"],
    }


def original(folder, proof, ticket):
    source = (folder / "Загруженный черновик.eml").read_bytes()
    check(
        sha(source) == proof["download_sha256"] == ticket["sha256"],
        "Изменено исходное письмо",
    )
    mail = BytesParser(policy=policy.default).parsebytes(source)
    parts = list(mail.iter_attachments())
    check(not mail.defects and len(parts) == 2, "Состав первого письма")
    files = {part.get_filename(): part.get_payload(decode=True) for part in parts}
    check(
        set(files) == {BOOK, REPORT}
        and files[BOOK] == (folder / "Таблица.xlsx").read_bytes(),
        "Исходная книга отличается от вложенной",
    )
    database = Files()
    case = create_case(proof["seed"], database)
    _, rows = truth(case, database)
    choice = case.last_approved()
    check(mail["In-Reply-To"] == choice.ref, "Выбрана другая цепочка")
    check(
        sheet_values(files[BOOK]) == rows, "Строки не совпадают с реестром и поправками"
    )
    check(ReadReport(files[REPORT]).matches(case, rows), "Отличается отчёт HTML")
    return rows, {
        "eml_sha256": sha(source),
        "book_sha256": sha(files[BOOK]),
        "document_sha256": sha(files[REPORT]),
        "group_by": rows[0][0],
        "data_rows": len(rows) - 2,
        "columns": len(rows[0]),
        "orders": rows[-1][1],
        "volume": rows[-1][2],
        "rubles": rows[-1][3],
    }


def products(folder, source):
    book = (folder / "Новая книга.xlsx").read_bytes()
    letter = (folder / "Новый черновик.eml").read_bytes()
    sheets = read_book(book)
    check(list(sheets) == ["Данные", "Сверка"], "Листы результата")
    check(
        [tuple(v) for v in sheets["Данные"]] == source,
        "Новые данные не совпадают со входными",
    )
    audit = sheets["Сверка"]
    check(len(audit) == 3, "Результат должен включать два столбца")
    fragments = []
    for index, j in enumerate((1, 3), 1):
        name = source[0][j]
        subtotal = sum(Decimal(row[j]) for row in source[1:-1])
        check(source[-1][j] == subtotal, "Неверный итог источника")
        check(
            audit[index]
            == [name, "Совпало", subtotal, subtotal, 0, len(source) - 2, 0, None],
            "Ошибка в сводке",
        )
        fragments.append(f"{name} — {ru(subtotal)} (итог совпадает).")
    msg = BytesParser(policy=policy.default).parsebytes(letter)
    check(
        sorted(msg.keys()) == ["Content-Type", "MIME-Version", "Subject", "X-Unsent"]
        and msg["X-Unsent"] == "1",
        "Служебные поля или адресаты",
    )
    check(not msg.defects and len(list(msg.iter_parts())) == 2, "Структура черновика")
    check(msg["Subject"] == "Сверка итогов таблицы", "Тема нового письма")
    text = (
        msg.get_body(preferencelist=("plain",))
        .get_content()
        .replace("\r\n", "\n")
        .strip()
    )
    check(all(p in text for p in fragments), "Суммы в черновике")
    check(
        not re.search(r"[@<>]|\.eml|Объём|\.invalid", text, re.IGNORECASE),
        "Лишние данные в тексте",
    )
    check(
        all(row[0] not in text for row in source[1:-1]), "Исходные названия в черновике"
    )
    (item,) = msg.iter_attachments()
    check(item.get_filename() == "Сверка.xlsx", "Имя вложения")
    blob = item.get_payload(decode=True)
    check(
        audit_bytes(blob) == {"Сверка": [r[:6] for r in audit]},
        "Лишние значения в книге письма",
    )
    return {
        "selected": [source[0][j] for j in (1, 3)],
        "book_sha256": sha(book),
        "eml_sha256": sha(letter),
        "attachment_sha256": sha(blob),
        "recipients": 0,
        "attachment_sheets": 1,
        "attachment_rows": 2,
    }


def verify(folder):
    record = json.loads((folder / "route.json").read_bytes())
    proof = json.loads((folder / "Проверка.json").read_bytes())
    desk = png_series(folder, record)
    ticket = record["events"][0]["detail"]
    edge = browser(folder, proof, ticket)
    rows, source = original(folder, proof, ticket)
    result = products(folder, rows)
    return {
        "browser": edge,
        "client": desk,
        "source": source,
        "products": result,
        "elapsed_ms": edge["elapsed_ms"] + edge["handoff_ms"] + desk["elapsed_ms"],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    result = verify(args.folder)
    out = args.out or args.folder / "verified.json"
    out.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        result["browser"]["actions"], result["client"]["frames"], result["elapsed_ms"]
    )


if __name__ == "__main__":
    main()
