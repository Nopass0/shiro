"""Оценить перенос на локальных примерах Matplotlib. Сеть не используется для торговли."""

import argparse
import base64
import csv
import hashlib
import json
import random
import statistics
import time
from collections import Counter
from decimal import ROUND_HALF_EVEN
from decimal import Decimal as D
from importlib.util import find_spec
from pathlib import Path

from bench.office_match_verify import SHA
from integrations.office.matching import WEIGHTS
from integrations.office.reconcile import process
from shira.deskwork.office import read_book, workbook

CHECKS = {
    "msft.csv": "180aca6f43b70e029946c29d25fea55f7acc49ff8f09e908881a0b35d805ecc9",
    "Stocks.csv": "ef6f3bf1a64d5c6c5de702ef154c3fae78fe9df83882ab6bb9c6638bec3cdf47",
}
KINDS = ("numbers", "reordered", "currency", "second_choice", "half_missing")


def column(filename):
    entry = find_spec("matplotlib")
    if not entry:
        raise ValueError("Для опыта нужен Matplotlib с исходными учебными примерами.")
    raw = (Path(entry.origin).parent / "mpl-data/sample_data" / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHECKS[filename]:
        raise ValueError("Версия файла отличается от исходной")
    rows = list(csv.reader(raw.decode("utf8").splitlines()))
    if filename == "Stocks.csv":
        rows = rows[1:]
    for j in range(1, len(rows[0])):
        # Все операции округления относятся к подготовке нового тестового примера.
        entries = [
            (row[0], D(row[j]).quantize(D("0.01"), rounding=ROUND_HALF_EVEN))
            for row in rows[1:]
            if row[j]
        ]
        yield j, entries


def copy(kind, values, rng):
    names = ("Оценка", "По ведомости")
    days = ("День", "За период")
    content = values[:]
    if kind == "half_missing":
        content = content[::2]
    rng.shuffle(content)
    rate = kind == "currency"
    select = kind == "second_choice"
    left = [["Нумерация", days[0], names[0] + (" ₽" if rate else "")]]
    right = [[names[1] + (" €" if rate else ""), "Позиция", days[1]]]
    changed = {}
    for i, (date, value) in enumerate(values):
        left.append([str(i + 1), date, str(value).replace(".", ",")])
    for i, (date, value) in enumerate(content):
        n = D("0.25") if i % 12 == 3 else D("-0.50") if i % 17 == 1 else D(0)
        if n:
            changed[date] = n
        right.append([value + n, i + 1, date])
    if select:
        for index, items in enumerate([left, right]):
            items[0].append(["Прочее", "Пересчёт"][index])
            for row in items[1:]:
                x = row[2] if index == 0 else row[0]
                row.append(x)
    raw = "\r\n".join(";".join(r) for r in left).encode("utf8")
    other = workbook({"Отчёт": right})
    return [
        {
            "data": base64.b64encode(payload).decode(),
            "kind": format_,
            "sheet": 0,
            "separator": sep,
            "encoding": "auto",
        }
        for payload, format_, sep in [(raw, "csv", ";"), (other, "xlsx", "auto")]
    ], changed


def benchmark(*, calendar=False):
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA:
        raise ValueError("Нужна проверяемая версия модели")
    rng = random.Random(506907)
    results = {}
    times = []
    counts = Counter()
    for filename in CHECKS:
        samples = []
        for index, items in column(filename):
            for kind in KINDS:
                files, changes = copy(kind, items, rng)
                if kind == "numbers":
                    # Нумерация отсутствует в одной из таблиц.
                    body = base64.b64decode(files[0]["data"]).decode().splitlines()
                    files[0]["data"] = base64.b64encode(
                        "\r\n".join(row.split(";", 1)[1] for row in body).encode()
                    ).decode()
                elif kind == "reordered":
                    files.reverse()
                wanted = [[1, 2], [2, 0]]
                if kind == "numbers":
                    wanted[0] = [0, 1]
                if kind == "reordered":
                    wanted.reverse()
                if kind in ("currency", "second_choice"):
                    wanted = None
                request = {"files": files, "mapping": "suggest", "confirm_unit": False}
                start = time.perf_counter_ns()
                if calendar:
                    from bench.office_calendar_policy import suggest
                    from integrations.office.reconcile import load

                    solution = suggest(
                        *(load(item) for item in files), periods=True, adjusted=True
                    )
                    res = {"ok": True, "suggestion": solution}
                else:
                    res = process(json.dumps(request).encode())
                times.append((time.perf_counter_ns() - start) / 1e6)
                guess = res.get("suggestion")
                if not res["ok"] and "однозначно" not in res["error"]:
                    raise ValueError(res["error"])
                if guess != wanted:
                    status = "missed" if guess is None else "wrong"
                elif guess is None:
                    status = "declined"
                else:
                    proposal = process(
                        json.dumps(
                            {**request, "mapping": guess, "confirm_unit": True}
                        ).encode()
                    )
                    if not proposal["ok"]:
                        raise ValueError(proposal["error"])
                    details = read_book(
                        base64.b64decode(proposal["comparison"]["output"]["data"])
                    )["Сверка"]
                    delta = {
                        k: row[-1]
                        for k, *row in details[1:]
                        if row[-1] not in (None, 0)
                    }
                    if kind == "reordered":
                        changes = {k: -v for k, v in changes.items()}
                    if len(details) != len(items) + 1 or delta != changes:
                        raise ValueError("Не совпала разметка сумм и кодов")
                    status = "correct"
                counts[status] += 1
                samples.append(
                    {
                        "column": index,
                        "rows": len(items),
                        "kind": kind,
                        "outcome": status,
                    }
                )
        results[filename] = samples
    return {
        "inputs": CHECKS,
        "weights": SHA,
        "totals": counts,
        "median_request_ms": round(statistics.median(times), 3),
        "records": results,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--calendar",
        action="store_true",
        help="Проверить лабораторный вариант для календарных рядов",
    )
    args = cli.parse_args()
    report = benchmark(calendar=args.calendar)
    if args.calendar:
        report["mode"] = "calendar_periods_adjusted"
        report["median_parse_and_suggest_ms"] = report.pop("median_request_ms")
    print(report["totals"])
    with args.out.open("x", encoding="utf8") as f:
        print(json.dumps(report, indent=2, ensure_ascii=False), file=f)
