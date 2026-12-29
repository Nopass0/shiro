"""Повторное чтение количества на исходных кадрах из native Windows CI.

Выход функции predict зависит только от пикселей. Для выставления оценки
восстанавливаем разметку из генератора bench.office_choices_window.Panel.
"""

import argparse
import hashlib
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from integrations.office import amounts
from integrations.office.choices import Choice
from integrations.office.counts import read as read_digits
from integrations.office.digits import Digits

TASKS = ("Итоги шт наибольшие 3", "Итоги шт наименьшие 2", "Итоги шт не меньше 4000")


def predict(model, frame, classifier=None):
    start = time.perf_counter()
    rows = model.scan(frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = [amounts.bounds(gray, r) for r in rows]
    t = time.perf_counter()
    net = model.address.ocr.net
    results = (
        amounts.read(net, gray, boxes)
        if classifier is None
        else read_digits(net, classifier, gray, boxes)
    )
    points = {}
    if results and all(results):
        values = [100 * int(n.text) for n in results]
        for q in TASKS:
            positions = amounts.parse(q).select(values)
            points[q] = [(rows[i].x, rows[i].y) for i in positions]
    finish = time.perf_counter()
    primary = [None] * len(rows)
    if boxes and all(boxes):
        primary = [
            v[0] for v in model.address.ocr._read(gray, boxes, lambda: False, height=22)
        ]
    return rows, primary, results, points, (finish - start) * 1000, (finish - t) * 1000


def key(row):
    n = len(row["names"])
    rng = random.Random(row["seed"])
    spacing = row["style"][3]
    locations = [(rng.randint(43, 132), 115 + j * spacing) for j in range(n)]
    truth = [str(rng.randint(4, 7673)) for _ in range(n)]
    return locations, truth


def expect(truth):
    values = list(map(int, truth))
    best = sorted(values, reverse=True)
    low = sorted(values)
    return {
        TASKS[0]: []
        if best[2] == best[3]
        else [i for i, v in enumerate(values) if v >= best[2]],
        TASKS[1]: []
        if low[1] == low[2]
        else [i for i, v in enumerate(values) if v <= low[1]],
        TASKS[2]: [i for i, v in enumerate(values) if v >= 4000],
    }


def positions(points, slots, spacing):
    found = []
    for x, y in points:
        matches = [
            i
            for i, (l, t) in enumerate(slots)
            if 0 <= x - l <= 16 and 0 <= y - t < spacing - 6
        ]
        if len(matches) != 1:
            return None
        found += matches
    return sorted(found)


def metrics(ms):
    return {
        "p50": round(statistics.median(ms), 2),
        "p95": round(float(np.percentile(ms, 95)), 2),
    }


def evaluate(model, folders, classifier=None):
    serial = hashlib.sha256()
    counts = Counter(
        {
            k: 0
            for k in [
                "wrong",
                "empty",
                "wrong_points",
                "wrong_selections",
                "missed_selections",
            ]
        }
    )
    errors = []
    run = []
    net = []
    for folder in folders:
        data = (folder / "result.json").read_bytes()
        serial.update(data)
        for task in json.loads(data)["scenarios"]:
            file = folder / task["steps"][0]["frame"]
            raw = file.read_bytes()
            serial.update(raw)
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            rows, baseline, guesses, decisions, ms, predict_ms = predict(
                model, frame, classifier
            )
            run.append(ms)
            net.append(predict_ms)
            slots, truth = key(task)
            n = len(truth)
            counts["frames"] += 1
            counts["numbers"] += n
            spacing = task["style"][3]
            ids = [positions([(r.x, r.y)], slots, spacing) for r in rows]
            if ids != [[i] for i in range(n)] or len(guesses) != n:
                counts["unmapped_frames"] += 1
                guesses = baseline = [None] * n
            complete = True
            for i, (v, one, guess) in enumerate(
                zip(truth, baseline, guesses, strict=True)
            ):
                counts["baseline_correct"] += int(one == v)
                if guess is None or v != guess.text:
                    complete = False
                    counts["empty" if guess is None else "wrong"] += 1
                    errors.append(
                        {
                            "file": file.relative_to(folder.parent).as_posix(),
                            "row": i + 1,
                            "target": v,
                            "observed": None if guess is None else guess.text,
                        }
                    )
                else:
                    counts["correct"] += 1
                    counts["first_pass" if guess.seen == 3 else "retry"] += 1
            counts["complete_frames"] += int(complete)
            for question, wanted in expect(truth).items():
                proposed = decisions.get(question, [])
                actual = positions(proposed, slots, spacing)
                counts["questions"] += 1
                counts["points"] += len(proposed)
                counts["empty_target"] += int(not wanted)
                if actual == wanted:
                    counts["exact_selections"] += 1
                elif not proposed:
                    counts["missed_selections"] += 1
                else:
                    counts["wrong_selections"] += 1
                    counts["wrong_points"] += (
                        len(proposed)
                        if actual is None
                        else len(set(actual) - set(wanted))
                    )
    return {
        "input_sha256": serial.hexdigest(),
        "counts": dict(counts),
        "all_ms": metrics(run),
        "digits_and_selection_ms": metrics(net),
        "errors": errors,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dev", type=Path, required=True)
    cli.add_argument("--hold", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--digits", type=Path)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    model = Choice()
    classifier = Digits(args.digits) if args.digits else None
    report = {
        "mode": "CPU, проверка чисел на первых кадрах уже снятых задач в Windows, без ввода",
        "tasks": TASKS,
        "weights": {
            p: hashlib.sha256(Path("models", p).read_bytes()).hexdigest()
            for p in ("window_caption.onnx", "window_box.npz")
        },
    }
    if args.digits:
        report["weights"]["office_digits.npz"] = hashlib.sha256(
            args.digits.read_bytes()
        ).hexdigest()
        report["mode"] += ". Повтор на известных примерах после доработки."
    for split, folders in [
        (
            "development",
            [
                args.dev / p
                for p in (
                    "office-choices",
                    "office-choice-holdout",
                    "office-choice-contrast",
                )
            ],
        ),
        ("repeat" if args.digits else "new_values", [args.hold]),
    ]:
        report[split] = evaluate(model, folders, classifier)
        print(split, report[split]["counts"], report[split]["all_ms"], flush=True)
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
