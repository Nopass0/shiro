"""Сравнение универсального OCR и цифрового распознавателя на одних ячейках."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from shira.calc_read import Grid, Reader, Unreadable
from shira.quick_ocr import QuickReader


def universal(ocr, gray, rects):
    return [
        int(digits) if (digits := re.sub("[^0-9]", "", word)) else None
        for word, _ in ocr.read(gray, rects)
    ]


def numeric(ocr, gray, rects):
    crops = [gray[y:b, x:r] for x, y, r, b in rects]
    try:
        return ocr.read(crops)
    except Unreadable:
        values = []
        for crop in crops:
            try:
                values.extend(ocr.read([crop]))
            except Unreadable:
                values.append(None)
        return values


def compare(root, out):
    cv2.setNumThreads(1)
    cases = sorted(root.glob("*.json"))
    if not cases:
        raise ValueError("Не найдено ни одного примера.")
    timings, metrics = {}, {}
    readers = {
        "display": (universal, QuickReader("models/display.onnx", punctuation=False)),
        "calc": (numeric, Reader()),
    }
    digest, seeds = hashlib.sha256(), set()
    for name in readers:
        timings[name] = []
        metrics[name] = {"correct": 0, "incorrect": 0, "rejected": 0}
    for i, source in enumerate(cases):
        image = source.with_suffix(".png").read_bytes()
        digest.update(source.read_bytes())
        digest.update(image)
        gray = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_GRAYSCALE)
        grid = Grid.locate(gray)
        record = json.loads(source.read_text(encoding="utf8"))
        seeds.add(record["seed"])
        boxes = [grid.rect(i, j) for i in range(1, 13) for j in range(1, 4)]
        labels = [val for row in record["values"] for val in row]
        for name in list(readers)[:: -1 if i % 2 else 1]:
            run, ocr = readers[name]
            t = time.perf_counter_ns()
            guesses = run(ocr, gray, boxes)
            timings[name].append((time.perf_counter_ns() - t) / 1e6)
            for target, actual in zip(labels, guesses, strict=True):
                key = (
                    "rejected"
                    if actual is None
                    else ("correct" if target == actual else "incorrect")
                )
                metrics[name][key] += 1
    if len(seeds) != 1 or seeds.intersection({453001, 632412}):
        raise ValueError("Необходима отдельная выборка.")
    for name, times in timings.items():
        metrics[name]["sheet_median_ms"] = round(statistics.median(times), 3)
        metrics[name]["sheet_p95_ms"] = round(
            sorted(times)[math.ceil(len(times) * 0.95) - 1], 3
        )
    report = {
        "scope": "Одинаковые 36 числовых ячеек на лист целиком, 6 обычных и 6 полужирных строк. Время чтения по готовым прямоугольникам без сетки и ввода. В display из текста удаляются все символы, кроме цифр. В calc при сомнении в одном числе вся группа повторно проверяется по отдельности только для измерения.",
        "seed": seeds.pop(),
        "sheets": len(cases),
        "cells": 36 * len(cases),
        "sha256": digest.hexdigest(),
        "model_sha256": {
            n: hashlib.sha256(Path("models", n).read_bytes()).hexdigest()
            for n in ("display.onnx", "calc.npz")
        },
        "metrics": metrics,
    }
    with out.open("x", encoding="utf8") as f:
        f.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(metrics)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    compare(args.root, args.out)


if __name__ == "__main__":
    main()
