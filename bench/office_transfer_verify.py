"""Повторно сверить две книги, черновик и отказ от неверной правки."""

import argparse
import csv
import hashlib
import io
import json
from decimal import Decimal
from email import policy
from email.parser import BytesParser
from pathlib import Path

from bench.office_envelope_verify import frame
from bench.office_mail_verify import audit_bytes, check, ru, sha
from shira.deskwork.office import read_book

INPUTS = {
    "А": "265012491cd0b0f6c83bdc6a549e627d04d4cba73536406de69605dc175aca8a",
    "Б": "f4ddf7c583b5d1f163358b7cb3e9e2e5c828c2bd9e3fbe3dd0e118eb155758f6",
    "В": "84e9f94c6a15fcb9745df8a9eac6795d0d5a52197f9113494353ec9b40532e97",
}
REQUEST = ["Сверь заказы и сумму без объёма", "Выбрать по окну"]
TEACH = [
    *REQUEST,
    "Объём",
    "Обучить на правке",
    "Предложить эту правку в следующей таблице",
]
SAVE = "Сохранить новый XLSX"


def events(folder):
    row = json.loads((folder / "route.json").read_bytes())
    items = row["events"]
    check(
        [ev["ms"] for ev in items] == sorted(ev["ms"] for ev in items),
        "Порядок действий",
    )

    def fields(kind):
        return [ev["detail"] for ev in items if ev["kind"] == kind]

    check(
        fields("drop") == [f"Реестр {name}.csv" for name in "АБАВ"],
        "Нарушен порядок файлов",
    )
    check(
        fields("prompt")
        == ["Сверь заказы, объём и сумму", "Проверь заказы, объём и сумму"] * 2,
        "Неверный запрос",
    )
    driver = [v["label"] for v in fields("driver")]
    check(
        driver
        == [
            *TEACH,
            SAVE,
            *REQUEST,
            "Применить правку",
            SAVE,
            "Подготовить письмо",
            "Сохранить черновик EML",
            *TEACH,
            *REQUEST,
        ],
        "Процедура подтверждения",
    )
    check(
        fields("checked") == [{"selected": [2, 3], "excluded": 1}],
        "Результат на второй таблице",
    )
    check(
        fields("blocked") == [{"selected": [1, 2, 3], "disputed": 1}]
        and items[-1]["kind"] == "blocked",
        "Случай с расхождением не пройден",
    )
    stages = [
        "start",
        "first",
        "prompt",
        "scan",
        "scan",
        "read",
        "corrected",
        "learned",
        "confirmed",
        "saved_first",
        "second",
        "prompt",
        "scan",
        "scan",
        "suggested",
        "accepted",
        "saved",
        "draft",
        "finished",
        "first",
        "prompt",
        "scan",
        "scan",
        "read",
        "corrected",
        "learned",
        "confirmed",
        "third",
        "prompt",
        "scan",
        "scan",
        "refused",
    ]
    pictures = fields("frame")
    check([s["stage"] for s in pictures] == stages, "Порядок кадров")
    check(
        row["captures"] == 8
        and all((p["stage"] == "scan") == p["capture"] for p in pictures),
        "Нужны два чтения каждой формы",
    )
    if row["transport"].startswith("Win32"):
        check(
            row["print_window"] + row["wm_printclient"] == len(pictures),
            "Пропущенный кадр Windows",
        )
    digest = hashlib.sha256()
    for i, ev in enumerate(items):
        if ev["kind"] == "frame":
            p = ev["detail"]
            check(p["file"] == f"{i:02}-{p['stage']}.png", "Неизвестное имя снимка")
            frame(folder / p["file"], (1120, 870), digest)
    return {
        "transport": row["transport"],
        "captures": row["captures"],
        "frames": len(pictures),
        "driver_presses": len(driver),
        "frames_sha256": digest.hexdigest(),
        "elapsed_ms": items[-1]["ms"],
    }


def recompute(folder, name):
    raw = (folder / f"Реестр {name}.csv").read_bytes()
    check(sha(raw) == INPUTS[name], "Исходный CSV изменился")
    original = list(csv.reader(io.StringIO(raw.decode("utf-8")), delimiter=";"))
    result = {}
    for index, field in enumerate(original[0][1:], 1):
        total = sum(Decimal(line[index]) for line in original[1:-1])
        result[field] = (index, total, Decimal(original[-1][index]))
    return original, result


def verify(folder):
    record = events(folder)
    out = folder / "Сверка Shiro"
    expected = {
        "Реестр А — сверка.xlsx",
        "Реестр Б — сверка.xlsx",
        "Черновик сверки 01.eml",
    }
    check({f.name for f in out.iterdir()} == expected, "Непредвиденные файлы")
    checks = []
    for name in "АБ":
        source, totals = recompute(folder, name)
        raw = (out / f"Реестр {name} — сверка.xlsx").read_bytes()
        data = read_book(raw)
        check(list(data) == ["Данные", "Сверка"], "Состав книги")
        actual = data["Данные"]
        check(
            actual[0] == source[0] and len(actual) == len(source), "Заголовки и длина"
        )
        for before, after in zip(source[1:], actual[1:], strict=True):
            check(
                before[0] == after[0]
                and [Decimal(n) for n in before[1:]] == [Decimal(n) for n in after[1:]],
                "Исходные строки",
            )
        audit = data["Сверка"]
        keep = [x for x in source[0][1:] if x != "Объём"]
        check(
            len(audit) == 3 and totals["Объём"][1] == totals["Объём"][2],
            "Неверный состав сверки",
        )
        for item, field in zip(audit[1:], keep, strict=True):
            _, total, before = totals[field]
            check(
                total == before
                and item
                == [field, "Совпало", total, total, 0, len(source) - 2, 0, None],
                "Суммы по строкам",
            )
        checks.append(
            {
                "headers": source[0],
                "selected": keep,
                "totals": [int(totals[f][1]) for f in keep],
                "sha256": sha(raw),
            }
        )
    raw = (out / "Черновик сверки 01.eml").read_bytes()
    message = BytesParser(policy=policy.default).parsebytes(raw)
    check(
        not message.defects
        and sorted(message.keys())
        == ["Content-Type", "MIME-Version", "Subject", "X-Unsent"]
        and message["X-Unsent"] == "1",
        "Ожидался локальный черновик без адресата",
    )
    check(
        message["Subject"] == "Сверка итогов таблицы"
        and len(list(message.iter_parts())) == 2,
        "Состав письма",
    )
    text = message.get_body(preferencelist=("plain",)).get_content()
    check(
        all(f"{f} — {ru(totals[f][1])} (итог совпадает)." in text for f in keep),
        "Числа в письме",
    )
    check(
        not any(
            v in text for v in ("Объём", "Реестр", "Златоуст", "Тверь", "Курск", "@")
        ),
        "Лишние поля в письме",
    )
    (part,) = message.iter_attachments()
    blob = part.get_payload(decode=True)
    check(
        part.get_filename() == "Сверка.xlsx"
        and audit_bytes(blob) == {"Сверка": [r[:6] for r in audit]},
        "Данные вложения",
    )
    _, blocked = recompute(folder, "В")
    _, value, prior = blocked["Объём"]
    check(value - prior == -5, "Нужно отрицательное расхождение в третьей копии")
    return {
        "record": record,
        "source_sha256": INPUTS,
        "books": checks,
        "mail_sha256": sha(raw),
        "attachment_sha256": sha(blob),
        "recipients": 0,
        "blocked": {
            "field": "Объём",
            "difference": int(value - prior),
            "written": False,
        },
    }


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("folder", type=Path)
    arg.add_argument("--out", type=Path)
    args = arg.parse_args()
    result = verify(args.folder)
    report = args.out or args.folder / "verified.json"
    with report.open("x", encoding="utf8") as file:
        print(json.dumps(result, ensure_ascii=False, indent=2), file=file)
    print(result["record"], result["blocked"])
