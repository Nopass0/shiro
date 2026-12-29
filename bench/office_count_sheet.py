"""Проверка двух форматов отображения количеств на парных рендерах egui."""

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from integrations.office import amounts
from integrations.office.choices import Choice
from integrations.office.digits import Digits

QUERY = "Итоги шт не меньше 0"


def inspect(model, digits, frame, whole):
    """На входе только изображение и режим отображения."""
    rows = model.scan(frame)
    if not 1 <= len(rows) <= 40:
        return [], []
    rows = amounts.resolve_symbol(model, frame, rows)
    labels = [r.label if r.confidence >= 0.82 and not r.checked else "" for r in rows]
    boxes = [amounts.total_bounds(frame, r, whole=whole) for r in rows]
    values = amounts.read_totals(
        model.address.ocr, frame, boxes, whole=digits if whole else None
    )
    return labels, [v for v, _ in values]


def stats(data):
    return {
        k: round(float(np.percentile(data, p)), 3)
        for k, p in (("median", 50), ("p95", 95))
    }


def run(folder):
    blob = (folder / "truth.json").read_bytes()
    corpus = json.loads(blob)
    digest = hashlib.sha256(blob)
    model = Choice()
    digits = Digits()
    labels = [s.casefold() for s in corpus["labels"]]
    book = defaultdict(Counter)
    times = defaultdict(list)
    readings = []
    for example in corpus["images"]:
        fmt = example["mode"]
        if fmt not in ("decimal", "plain"):
            continue
        image = (folder / example["name"]).read_bytes()
        digest.update(image)
        frame = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        whole = fmt == "plain"
        scale = str(example["scale"])
        start = time.perf_counter_ns()
        cpu = time.thread_time_ns()
        words, values = inspect(model, digits, frame, whole)
        micros = (time.thread_time_ns() - cpu) / 1e6
        elapsed = (time.perf_counter_ns() - start) / 1e6
        times[fmt, "cpu"].append(micros)
        times[fmt, "wall"].append(elapsed)
        expect = [n * 100 for n in example["values"]]
        totals = Counter(
            pages=1,
            numbers=len(expect),
            fully_read=int(values == expect),
            rejected=int(not values),
            wrong_number=int(bool(values) and values != expect),
            all_labels=int(labels == words),
            ready=int(labels == words and expect == values),
            negative=sum(v < 0 for v in expect),
        )
        if whole:
            # Проверим на этих же пикселях дополнительно полный пользовательский маршрут.
            sent = model.choose(frame, QUERY)
            hits = sent["hits"]
            correct = (
                len(hits) == len(expect)
                and [h["value"] for h in hits] == expect
                and [h["label"] for h in hits] == labels
                and [h["selected"] for h in hits] == [v >= 0 for v in expect]
            )
            abstain = not hits and not any(v >= 0 for v in expect)
            totals["final_exact"] += int(correct or abstain)
            totals["final_wrong"] += int(bool(hits) and not correct)
        book[fmt].update(totals)
        book[fmt + "@" + scale].update(totals)
        if not totals["ready"]:
            readings.append(
                {
                    "frame": example["name"],
                    "labels_ok": labels == words,
                    "values": values,
                }
            )
    return {
        "seed": corpus["seed"],
        "images_sha256": digest.hexdigest(),
        "query": QUERY,
        "stats": dict(book),
        "milliseconds": {
            f + "_" + metric: stats(data) for (f, metric), data in times.items()
        },
        "misses": readings,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = {}
    for folder in args.input:
        trial = run(folder)
        report[str(trial["seed"])] = trial
        print(
            trial["seed"],
            trial["stats"]["decimal"],
            trial["stats"]["plain"],
            flush=True,
        )
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
