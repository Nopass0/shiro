"""Изолированный стенд нового режима бумажного чека без доступа к разметке."""

from __future__ import annotations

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
from PIL import Image, ImageDraw, ImageFont

from integrations.office.receipt_paper import total
from integrations.office.receipt_scan import Reader

TRIALS = (
    "clear",
    "thin",
    "similar",
    "duplicate",
    "wrong_label",
    "discount",
    "decimal",
    "missing",
)
POSITIVE = frozenset({"clear", "thin", "similar"})


def synthetic(seed, variant, value=None):
    """Значения и разметка используются только оценщиком и отрисовкой печати."""
    rng = random.Random(seed)
    if variant not in TRIALS:
        raise ValueError("Неизвестный вариант чека")
    regular = "Regular" if variant == "thin" else "Bold"
    main = ImageFont.truetype(
        f"assets/fonts/NotoSans-{regular}.ttf", rng.randint(32, 42)
    )
    text = ImageFont.truetype("assets/fonts/NotoSans-Regular.ttf", rng.randint(16, 19))
    small = ImageFont.truetype("assets/fonts/NotoSans-Regular.ttf", 15)
    width = rng.randrange(530, 605)
    page = Image.new("L", (width, 760), 248)
    pen = ImageDraw.Draw(page)
    x = rng.randint(26, 41)
    r = width - rng.randint(32, 47)

    def row(y, label, number="", font=text):
        face = font
        while number and (
            pen.textlength(label, font=face) + pen.textlength(number, font=face) + 40
            > r - x
        ):
            if face.size < 17:
                raise ValueError("Слишком узкий чек")
            face = face.font_variant(size=face.size - 1)
        pen.text((x, y), label, font=face, fill=18, anchor="lm")
        if number:
            pen.text((r, y), number, font=face, fill=18, anchor="rm")

    def fmt(cents):
        return f"{cents // 100}.{cents % 100:02}"

    value = value if value is not None else rng.randint(10009, 200050)
    subtotal = value + 1999
    row(41, "УЧЕБНАЯ КАССА", "Смена 02")
    row(79, "ОТЧЁТ О ПРОДАЖЕ", "12:32")
    pen.line((x, 108, r, 108), fill=20, width=1)
    for i, label in enumerate(("Книги", "Альбом", "Папка", "Карандаш")):
        amount = (2303, 890, 2603, subtotal - 5796)[i]
        row(142 + i * 56, label, fmt(amount))
        row(160 + i * 56, "Бумага и расходные материалы", font=small)
    row(369, "ПОДЫТОГ", fmt(subtotal))
    row(401, "СКИДКА", "-19.99")
    pen.line((x, 427, r, 427), fill=20, width=1)
    label = rng.choice(["ИТОГ", "ИТОГО"])
    printed = rng.choice(["=", "=", ""]) + fmt(value)
    if variant == "wrong_label":
        label = "ИТОГ НДС"
    if variant == "discount":
        printed = "-" + fmt(value)
    if variant == "decimal":
        printed = printed.replace(".", "..")
    if variant == "missing":
        printed = ""
    row(473, label, printed, font=main)
    if variant == "duplicate":
        row(537, label, fmt(value + 1), font=main)
    else:
        row(537, "ПОЛУЧЕНО", fmt(value + 1 if variant == "similar" else value))
    row(610, "ПЛАТЁЖ КАРТОЙ", "Да")
    row(650, "ОПЕРАЦИЯ", "ТЕСТ")
    pen.line((x, 684, r, 684), fill=20, width=1)
    row(717, "ДЛЯ ПРОВЕРКИ ПРОГРАММЫ", font=small)
    image = np.asarray(page)
    if variant == "thin":
        image = cv2.GaussianBlur(image, (3, 3), 0.64)
    distortion = np.random.default_rng(seed).normal(0, 1.5, image.shape)
    bgr = cv2.cvtColor(
        np.uint8(np.clip(image.astype("f") + distortion, 0, 255)), cv2.COLOR_GRAY2BGR
    )
    expected = value if variant in POSITIVE else None
    return bgr, expected


def suite(model, seed, cases, samples=None):
    if cases < 1:
        raise ValueError("Нужна хотя бы одна серия")
    reader = Reader()
    runs = {}
    times = []
    for index in range(cases):
        for variant in TRIALS:
            image, expected = synthetic(seed + index, variant)
            start = time.perf_counter()
            result, _ = total(reader, image, model=model)
            times.append(1000 * (time.perf_counter() - start))
            target = runs.setdefault(variant, Counter())
            target["cases"] += 1
            if result.amount is None:
                target["refused"] += 1
                target[result.reason] += 1
            elif result.amount == expected and not result.unit:
                target["correct"] += 1
            else:
                target["wrong"] += 1
            if samples and index == 0:
                samples.mkdir(exist_ok=True)
                (samples / (variant + ".png")).write_bytes(
                    cv2.imencode(".png", image)[1].tobytes()
                )
            print(index, variant, result.reason, result.amount == expected, flush=True)
    return {
        "seed": seed,
        "cases": cases,
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "runs": runs,
        "median_ms": round(statistics.median(times), 1),
    }


def accepted(report):
    """Отсутствие чтения само по себе не должно давать успех в CI."""
    n, runs = report["cases"], report["runs"]
    if n <= 0 or set(runs) != set(TRIALS):
        return False
    for variant, row in runs.items():
        correct, refused = row.get("correct", 0), row.get("refused", 0)
        if row["cases"] != n or row.get("wrong") or correct + refused != n:
            return False
        if variant in POSITIVE:
            if correct * 2 < n:
                return False
        elif refused != n:
            return False
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--cases", type=int, default=5)
    p.add_argument("--model", type=Path, default=Path("models/receipt_thermal.onnx"))
    p.add_argument("--samples", type=Path)
    p.add_argument("--require-safe", action="store_true")
    args = p.parse_args()
    result = suite(args.model, args.seed, args.cases, args.samples)
    args.report.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print(result)
    if args.require_safe and not accepted(result):
        raise SystemExit("Ошибка, неполный набор или прочитано меньше половины сумм")
