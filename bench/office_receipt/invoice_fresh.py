"""Контроль новых вёрсток и неоднозначных полей. Разметку строит только генератор."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bench.office_mail_verify import check
from integrations.office.receipt_scan import Reader, components, divide
from shira.window_units import CaptionReader

from .evaluate import identity, localized
from .invoice_forms import MONEY

FACES = (
    "NotoMono-Regular.ttf",
    "OpenSans-Italic.ttf",
    "NotoSans-Italic.ttf",
    "DejaVuSerifCondensed-Bold.ttf",
)
EXTRA = (
    "OpenSans-LightItalic.ttf",
    "DejaVuSansMono-BoldOblique.ttf",
    "LiberationMono-BoldItalic.ttf",
    "DejaVuSerif-BoldItalic.ttf",
)
STYLES = ("narrow", "paired", "banner")
FIELDS = (
    "К оплате",
    "Сумма на дату",
    "Итого",
    "Остаток",
    "Всего к оплате",
    "Стоимость работ",
)
KINDS = (
    "clean",
    "duplicate",
    "cent",
    "suffix",
    "credit",
    "different",
    "loss",
    "units",
    "equal",
    "missing",
    "exact",
    "bad",
)


@dataclass(frozen=True)
class Target:
    query: str
    total: int
    unit: str
    place: tuple | None


def printed(value, decimal, group):
    main = f"{abs(value) // 100:,}".replace(",", group)
    return ("-" if value < 0 else "") + main + decimal + f"{abs(value) % 100:02}"


def page(seed, i, faces=FACES):
    rng = random.Random(seed)
    kind = KINDS[i % len(KINDS)]
    layout = STYLES[(i // len(KINDS)) % len(STYLES)]
    face = faces[(i // (len(KINDS) * len(STYLES))) % len(faces)]
    size = rng.choice([19, 22, 24, 27, 30])
    font = ImageFont.truetype(face, size)
    base = ImageFont.truetype("DejaVuSans.ttf", 18)
    w, h = 1240, 666
    im = Image.new("RGB", (w, h), "#f2f5f9")
    d = ImageDraw.Draw(im)
    dark = rng.random() < 0.24
    bg = "#13223c" if dark else "#ffffff"
    fg = "#e2eef4" if dark else "#172b39"
    if layout == "banner":
        d.rectangle([0, 0, w, 98], fill="#173748")
        d.text(
            (46, 30), "Сверка по акту   /   проверочная копия", font=font, fill="white"
        )
        left = rng.randint(60, 106)
        right = w - rng.randint(90, 145)
    elif layout == "narrow":
        left = rng.randint(110, 195)
        right = w - rng.randint(110, 195)
    else:
        left = rng.randint(48, 88)
        right = w - rng.randint(48, 88)
    d.rounded_rectangle((left - 27, 120, right + 26, 580), 14, fill=bg)
    d.text((left, 149), "Учебный счёт", font=base, fill=fg)
    d.text(
        (right, 149), str(rng.randrange(10000, 90000)), font=base, anchor="ra", fill=fg
    )
    d.line((left, 188, right, 188), fill="#778090", width=1)

    value = rng.randint(106, 96305054) * (-1 if kind in ("loss", "credit") else 1)
    query = rng.choice(FIELDS)
    unit = rng.choice(tuple(MONEY))
    group = rng.choice([" ", "", " "])
    dot = rng.choice([",", "."])
    amount = printed(value, dot, group)
    caption = query
    currency = unit
    if kind == "units":
        currency = rng.choice(
            ["CNY", "RUR", "USN", "GBP", "KZT", "JPY", "EUR EUR", "RUB USD"]
        )
    elif kind == "suffix":
        caption += rng.choice([" со скидкой", " за год", " по услугам", " без НДС"])
    elif kind == "missing":
        caption = rng.choice(["Всего строк", "Ставка", "Скидка"])
    elif kind == "bad":
        amount = rng.choice(
            [amount[:-1], amount + "0", amount[:-2] + dot + amount[-2:]]
        )
    target_value = amount + " " + currency + rng.choice(["", "."])
    rows = [
        ("Оборот", printed(value - 1, dot, group) + " " + unit),
        (
            "Платежи",
            printed(value if kind == "equal" else value + 1, dot, group) + " " + unit,
        ),
        (caption, target_value),
    ]
    if kind in ("duplicate", "different"):
        rows.append(
            (
                query,
                target_value
                if kind == "duplicate"
                else printed(value + 1, dot, group) + " " + unit,
            )
        )
    else:
        rows.append(("Итого за период", printed(value + 1, dot, group) + " " + unit))
    if kind == "cent":
        rows[1] = ("Аванс", printed(value + 1, dot, group) + " " + unit)
    order = list(range(len(rows)))
    rng.shuffle(order)
    place = None
    for index, pos in enumerate(order):
        title, data = rows[pos]
        top = 234 + index * rng.randint(75, 83)
        letter = title + ":"
        if layout == "narrow":
            start = left + round(d.textlength(letter + " ", font=font))
        else:
            start = right - round(d.textlength(data, font=font))
        label = d.textbbox((left, top), letter, anchor="ls", font=font)
        box = d.textbbox((start, top), data, anchor="ls", font=font)
        check(label[2] <= box[0] + 1 and box[2] < w - 8, "Слишком узкий макет")
        d.text((left, top), letter, anchor="ls", font=font, fill=fg)
        d.text((start, top), data, anchor="ls", font=font, fill=fg)
        if pos == 2 and i % 2 == 0:
            place = box
    d.text((left, 533), "Сверьте итог с приложенной таблицей", font=base, fill=fg)
    raw = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    if rng.random() < 0.34:
        raw = cv2.GaussianBlur(raw, (3, 3), rng.uniform(0.45, 0.75))
    return raw, Target(query, value, MONEY[unit], place), face, kind, layout


def grade(result, box, target):
    if target.place is None:
        return "refused" if result.amount is None else "false_positive"
    if result.amount is None:
        return "missed"
    if (result.amount, result.unit) != (target.total, target.unit):
        return "wrong"
    if not localized(box, target.place):
        return "wrong_position"
    return "correct"


def run(seed, count, model=None, extra=False):
    faces = EXTRA if extra else FACES
    check(
        0 < count <= 1500 and count % (len(KINDS) * len(STYLES) * len(FACES)) == 0,
        "Неравные группы",
    )
    reader = Reader(invoices=False)
    network = CaptionReader(model) if model else None
    baseline = Counter()
    result = Counter()
    by = {}
    mistakes = []
    elapsed = []
    seal = hashlib.sha256()
    for i in range(count):
        frame, target, face, kind, layout = page(seed + i, i, faces)
        t = time.process_time_ns()
        observed, _, box = reader.observation(frame, target.query)
        baseline[grade(observed, box, target)] += 1
        if network and observed.amount is None:
            from integrations.office.receipt_invoice import locate

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            boxes, _ = divide(gray, components(gray))
            observed = locate(reader, network, gray, boxes, target.query, observed)
            box = observed.number
        elapsed.append((time.process_time_ns() - t) / 1e6)
        outcome = grade(observed, box, target)
        result[outcome] += 1
        if outcome not in ("correct", "missed", "refused"):
            mistakes.append([i, kind, layout, face, outcome])
        for group in (kind, face, layout):
            by.setdefault(group, Counter())[outcome] += 1
        seal.update(hashlib.sha256(frame.tobytes()).digest())
        if i % 72 == 71:
            print(i + 1, result, flush=True)
    return {
        "source": "Учебные суммы, авторские формы. Ожидания используются только при проверке.",
        "seed": seed,
        "count": count,
        "images": seal.hexdigest(),
        "models": identity(),
        "fonts": {
            k: hashlib.sha256(
                Path(ImageFont.truetype(k, 23).path).read_bytes()
            ).hexdigest()
            for k in faces
        },
        "result": result,
        "extra": extra,
        "baseline": baseline,
        "invoice_sha256": hashlib.sha256(model.read_bytes()).hexdigest()
        if model
        else None,
        "by": by,
        "mistakes": mistakes,
        "cpu_ms": np.round(np.percentile(elapsed, [50, 95, 100]), 2).tolist(),
    }


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("output", type=Path)
    arg.add_argument("--seed", type=int, required=True)
    arg.add_argument("--count", type=int, default=432)
    arg.add_argument("--model", type=Path)
    arg.add_argument("--extra", action="store_true")
    args = arg.parse_args()
    report = run(args.seed, args.count, args.model, args.extra)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    check(
        not report["mistakes"]
        and report["result"].get("correct", 0) > 0
        and report["result"].get("refused", 0) == args.count // 2,
        "Пропущены опасные случаи либо нет положительного результата",
    )
