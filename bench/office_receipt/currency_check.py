"""Три буквенных валюты на новых ценах. Сопоставление нескольких способов отказа.

Фильтры не видят разметки. Для сравнения используется один и тот же
сигнал OCR, поэтому задержку клиента замеряем отдельно.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bench.office_mail_verify import check
from integrations.office.proof import cents
from integrations.office.receipt_scan import (
    Reader,
    components,
    number_part,
)

from .currency import UNITS, Currency, variants

TRAIN = (
    "LiberationSans-Bold.ttf",
    "LiberationSerif-Regular.ttf",
    "OpenSans-Regular.ttf",
    "DejaVuSans.ttf",
)
FRESH = (
    "LiberationSerif-Italic.ttf",
    "DejaVuSerifCondensed.ttf",
    "OpenSans-ExtraBold.ttf",
    "LiberationSans-Italic.ttf",
)
NEG_TRAIN = (
    "RUR",
    "CNY",
    "US0",
    "USN",
    "EUR1",
    "дол",
    "R8B",
    "UDS",
    "рубл",
    "UIR",
    "013",
    "JPY",
    "pys",
    "шт",
)
NEG_FRESH = (
    "RJB",
    "RUBS",
    "R0B",
    "EUF",
    "U5D",
    "EUK",
    "CAD",
    "BYN",
    "ARM",
    "UОD",
    "CHF",
    "URD",
    "NOK",
    "AUS",
)
MODES = ("vocabulary", "full", "one", "letters", "model", "pair", "client")


def cases(seed, n, hold):
    rng = random.Random(seed)
    faces = FRESH if hold else TRAIN
    negatives = NEG_FRESH if hold else NEG_TRAIN
    for i in range(n):
        kind = ("accept", "negative", "accept", "layout", "accept", "invalid")[i % 6]
        font = rng.choice(faces)
        amount = rng.randint(101, 97_000_000)
        if rng.random() < 0.25:
            amount = -amount
        group = rng.choice((" ", "", " "))
        decimal = rng.choice((".", ","))
        whole = f"{abs(amount) // 100:,}".replace(",", group)
        rendered = (
            ("-" if amount < 0 else "") + whole + decimal + f"{abs(amount) % 100:02d}"
        )
        label = rng.choice(tuple(UNITS))
        unit = UNITS[label]
        punctuation = rng.choice(("", ".", "."))
        if kind == "negative":
            label = rng.choice(negatives)
        elif kind == "layout":
            label = rng.choice(
                (
                    label + " USD",
                    "USD " + label,
                    label + " 1,22",
                    "7,23 " + label,
                    "3",
                    "КГ",
                    label + "/" + label,
                )
            )
        elif kind == "invalid":
            rendered = rng.choice(
                (
                    rendered[:-1],
                    rendered + "2",
                    rendered.replace(decimal, decimal * 2),
                    rendered.replace(decimal, "." + ","),
                    rendered[:-3],
                )
            )
        if rng.random() < 0.16:
            label = label.lower()
        text = rendered + " " + label + punctuation
        f = ImageFont.truetype(font, rng.choice((18, 20, 22, 24, 25, 28, 32, 36)))
        ink = Image.new("L", (640, 74), 244)
        ImageDraw.Draw(ink).text((26, 16), text, font=f, fill=rng.randrange(12, 66))
        raw = np.asarray(ink)
        if rng.random() < 0.25:
            raw = cv2.GaussianBlur(raw, (3, 3), rng.uniform(0.4, 0.86))
        if rng.random() < 0.22:
            raw = 255 - raw
        yield raw, kind, (amount, unit) if kind == "accept" else None


def read(reader, gray):
    boxes = components(gray)
    if len(boxes) != 1:
        return {}, None
    box = boxes[0]
    secondary = [
        net._read(gray, [box], lambda: False, height=h)[0]
        for net, h in ((reader.caption, 22), (reader.table, 19), (reader.table, 24))
    ]
    results = {"client": reader.number(gray, box)}
    values = []
    for text, prob in secondary:
        if prob < 0.86:
            continue
        norm = text.upper().rstrip(".,")
        for label, unit in UNITS.items():
            if norm.endswith(label):
                amount = cents(norm[:-3].rstrip())
                if amount is not None:
                    values.append((amount, unit))
    if values:
        value, count = Counter(values).most_common(1)[0]
        if count >= 2:
            results["vocabulary"] = value
    results.update(variants(reader, gray, box, secondary) or {})
    # Единочный запуск сети, без доверия значениям словаря.
    core = number_part(gray, box)
    if not core:
        return results, None
    suffix = core[2], box[1], box[2], box[3]
    before = time.process_time_ns()
    iso = reader.currency.read(gray, suffix)
    t = (time.process_time_ns() - before) / 1e6
    return results, (iso, t)


def run(args):
    cv2.setNumThreads(1)
    reader = Reader()
    reader.currency = Currency(args.model)
    stats = {x: Counter() for x in MODES}
    types = Counter()
    times = []
    mistakes = []
    fingerprint = sha256()
    for i, (gray, kind, target) in enumerate(cases(args.seed, args.n, args.fresh)):
        fingerprint.update(sha256(gray.tobytes()).digest())
        types[kind] += 1
        values, item = read(reader, gray)
        if item:
            times.append(item[1])
        for mode in MODES:
            result = values.get(mode)
            outcome = (
                ("correct" if target else "rejected")
                if target == result
                else (
                    "missed"
                    if result is None
                    else "wrong"
                    if target
                    else "false_positive"
                )
            )
            stats[mode][outcome] += 1
            if outcome in ("false_positive", "wrong"):
                mistakes.append((i, mode, kind))
        if (i + 1) % 150 == 0:
            print(i + 1, stats, flush=True)
    packet = {
        "source": "Придуманные суммы и помехи, без документов и экранов.",
        "seed": args.seed,
        "n": args.n,
        "fresh": args.fresh,
        "sha256": sha256(args.model.read_bytes()).hexdigest(),
        "fonts": list(FRESH if args.fresh else TRAIN),
        "images_sha256": fingerprint.hexdigest(),
        "events": types,
        "metrics": stats,
        "mistakes": mistakes,
        "timed": len(times),
        "network_ms": np.round(np.percentile(times, [50, 95, 100]), 3).tolist(),
    }
    with args.output.open("x", encoding="utf8") as f:
        json.dump(packet, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(stats, packet["network_ms"], flush=True)
    if args.require_safe:
        safe = stats["client"]
        check(
            safe["wrong"] == safe["false_positive"] == 0 and safe["correct"] > 0,
            "Опасное решение",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n", type=int, default=1200)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--require-safe", action="store_true")
    run(p.parse_args())
