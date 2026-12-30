"""Независимая проверка локальных снимков двух окон, без открытия файлов пользователя."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import cv2

from integrations.office.pair_pixels import (
    Uncertain,
    WindowTable,
    by_group,
    cents,
    locate,
)

from .office_pair_apps import checked, digest
from .train_office_pair_pixels import pages, source


def classify(number, target):
    if number is None:
        return "unclear"
    return "correct" if number == target else "incorrect"


def stats(values):
    return {
        "n": len(values),
        "median": round(float(statistics.median(values)), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def evaluate(src, report, *, strict=True):
    root = Path("models")
    reader = WindowTable(root)
    records = source(src)
    fit = json.loads(Path("reports/office-native-pair-fit.json").read_bytes())
    transfer = records.get("transfer", False)
    if transfer:
        checked(abs(fit["source"] - records["seed"]) > records["n"] + 18)
    count = records["n"]
    contents = {
        "transfer": transfer,
        "seed": records["seed"],
        "n": count,
        "msi": records["msi"],
        "platform": records["platform"],
        "method": "Одно измерение CPU после загрузки весов. Включена разметка таблицы по изображению.",
        "weights": {
            name: digest((root / name).read_bytes())
            for name in (
                "office_pair_digits.npz",
                "office_pair_fonts.npz",
                "window_numbers.onnx",
            )
        },
    }
    checked(contents["weights"]["office_pair_digits.npz"] == fit["sha256"])
    totals = {}
    results = []
    durations = []
    openings = []
    for entry, win, image in pages(src, range(count)):
        kind = win["kind"]
        if kind == "Calc":
            openings.append(
                entry["ms"] if transfer else sum(a["ms"] for a in entry["windows"])
            )
        target = [
            n if n is not None else "blank" for row in entry["truth"] for n in row[1:]
        ]
        total = totals.setdefault(kind, Counter())
        total["cells"] += len(target)
        total["negative"] += sum(v != "blank" and v < 0 for v in target)
        total["empty"] += target.count("blank")
        start = time.perf_counter()
        table = None
        try:
            table = locate(image, kind)
            recognized = (
                reader.compare(image, table)
                if 3 * len(table.rows) == len(target)
                else []
            )
        except Uncertain:
            recognized = []
        elapsed = round((time.perf_counter() - start) * 1000, 3)
        durations.append(elapsed)
        checks = {
            "i": entry["i"],
            "app": kind,
            "rows": len(table.rows) if table else 0,
            "ms": elapsed,
        }
        if recognized:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            cuts = [box for row in table.rows for box in row[1:]]
            base = by_group(reader.numeric, gray, cuts, lambda: False, heights=(22,))
            raw = [cents(words[0][0]) for words in base]
            iso = [j.isolated if j.confidence >= 0.90 else None for j in recognized]
            final = [j.confirmed() for j in recognized]
        else:
            total["unread_tables"] += 1
            raw = iso = final = [None] * len(target)
        for approach, values in [("raw", raw), ("isolated", iso), ("final", final)]:
            for n, expected in zip(values, target, strict=True):
                total[f"{approach}_{classify(n, expected)}"] += 1
        issues = [
            {"index": i, "expected": e, "read": n}
            for i, (e, n) in enumerate(zip(target, final, strict=True))
            if n != e
        ]
        checks.update(correct=len(target) - len(issues), read=final, issues=issues)
        results.append(checks)
        total["complete"] += int(not issues)
        print(
            checks["i"], kind, elapsed, len(issues), "пропусков или ошибок", flush=True
        )
    complete = sum(
        not (a["issues"] or b["issues"])
        for a, b in zip(results[::2], results[1::2], strict=True)
    )
    totals["both"] = sum(totals.values(), Counter())
    contents.update(
        totals=totals,
        complete=complete,
        read_ms=stats(durations),
        windows_ms=stats(openings),
        windows_total_ms=sum(openings),
        results=results,
    )
    report.write_text(
        json.dumps(contents, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(
        totals["both"],
        "целых пар",
        complete,
        "из",
        count,
        stats(durations),
        stats(openings),
        flush=True,
    )
    if strict:
        checked(
            len(results) == 2 * count
            and complete * 10 >= 8 * count
            and totals["both"]["final_incorrect"] == 0
            and totals["both"]["final_correct"] * 100 >= 95 * totals["both"]["cells"]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    opts = parser.parse_args()
    evaluate(opts.src, opts.report)
