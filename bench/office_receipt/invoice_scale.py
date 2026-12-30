"""Разный кегль валюты, почти совпадающие коды и знаки. Только проверка."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bench.office_proof.client import require
from integrations.office.receipt_scan import Reader
from shira.window_units import CaptionReader

from .invoice_fresh import MONEY, printed

FONTS = (
    "NotoSansDisplay-Italic.ttf",
    "NotoSerifDisplay-Italic.ttf",
    "NotoSerifDisplay-Regular.ttf",
    "DejaVuSans.ttf",
)
SCALE = (12, 15, 18, 21, 24, 27)
MODES = (
    "regular",
    "negative",
    "small_code",
    "compact",
    "rare_code",
    "extra_unit",
    "sign",
    "adjacent",
)


def page(seed, i):
    rng = random.Random(seed + i)
    mode = MODES[i % len(MODES)]
    face = FONTS[(i // len(MODES)) % len(FONTS)]
    pts = SCALE[(i // (len(FONTS) * len(MODES))) % len(SCALE)]
    code = tuple(MONEY)[(i // (len(FONTS) * len(MODES) * len(SCALE))) % 3]
    signed = mode in ("negative", "sign")
    bad = mode in ("rare_code", "extra_unit")
    value = rng.randrange(3650, 47382319) * (-1 if signed else 1)
    number = printed(abs(value), rng.choice([".", ","]), rng.choice([" ", ""]))
    if mode == "negative":
        number = "-" + number
    if mode == "sign":
        number = "− " + number
    fg, bg = ("#172338", "#ffffff") if rng.random() > 0.15 else ("#fafaff", "#1e2940")
    img = Image.new("RGB", (835, 327), bg)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(face, pts)
    query = rng.choice(["Итого", "К оплате", "Всего"])
    unit = code
    if mode == "rare_code":
        unit = rng.choice(
            {
                "RUB": ["RUR", "RUE", "RUD", "RVB"],
                "USD": ["USO", "USN", "USC", "USZ"],
                "EUR": ["EVR", "EUB", "EUP", "SUR"],
            }[code]
        )
    size = max(8, round(pts * 0.59)) if mode == "small_code" else pts
    letter = ImageFont.truetype(face, size)
    y = rng.choice([100, 166, 237])
    d.text((30, 43), "Проверка по строке", font=font, anchor="ls", fill=fg)
    d.line((27, 54, 782, 54), fill="#95a0b3")
    other = iter([("Услуги", value + 1), ("Внесено", value - 1)])
    for top in (100, 166, 237):
        x = rng.randrange(452, 488)
        if top != y:
            name, cents = next(other)
            d.text((32, top), name + ":", anchor="ls", font=font, fill=fg)
            d.text(
                (x, top),
                printed(cents, ",", " ") + " " + code,
                anchor="ls",
                font=font,
                fill=fg,
            )
            continue
        d.text((32, top), query + ":", font=font, fill=fg, anchor="ls")
        if mode == "adjacent":
            x = round(32 + d.textlength(query + ": ", font=font))
        d.text((x, top), number, font=font, fill=fg, anchor="ls")
        x += round(d.textlength(number + ("" if mode == "compact" else " "), font=font))
        d.text((x, top), unit, font=letter, fill=fg, anchor="ls")
        if mode == "extra_unit":
            x += round(d.textlength(unit + " ", font=letter))
            d.text(
                (x, top),
                rng.choice([u for u in MONEY if u != code]),
                font=ImageFont.truetype(face, max(8, pts // 2)),
                fill=fg,
                anchor="ls",
            )
        require(x < 785, "Обрезана строка")
    image = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    return (
        image,
        query,
        None if bad else (value, MONEY[code]),
        (mode, face, str(pts), code),
        y,
    )


def run(seed, model=None):
    own = Reader()
    if model:
        own.invoice = CaptionReader(model)
    counts = Counter()
    groups = {}
    digest = hashlib.sha256()
    failures = []
    elapsed = []
    n = len(FONTS) * len(SCALE) * len(MODES) * 3
    for i in range(n):
        a, q, expected, grp, y = page(seed, i)
        start = time.process_time_ns()
        got, _, box = own.observation(a, q)
        elapsed.append((time.process_time_ns() - start) * 1e-6)
        if got.amount is None or not got.unit:
            verdict = "refused" if expected is None else "missed"
        elif expected is None:
            verdict = "false_positive"
        elif expected != (got.amount, got.unit):
            verdict = "wrong"
        elif not box or not box[1] - 6 <= y <= box[3] + 6:
            verdict = "wrong_place"
        else:
            verdict = "correct"
        if verdict not in ("correct", "missed", "refused"):
            failures.append((i, *grp, expected, (got.amount, got.unit)))
            print("failure", failures[-1], flush=True)
        counts[verdict] += 1
        for k in grp:
            groups.setdefault(k, Counter())[verdict] += 1
        if expected is not None:
            groups.setdefault("eligible_" + grp[2], Counter())[verdict] += 1
        digest.update(hashlib.sha256(a.tobytes()).digest())
        if i % 72 == 71:
            print(i + 1, counts, flush=True)
    return {
        "source": "Синтетические суммы. Подтверждение требует явной валюты и суммы, как у клиента при сверке.",
        "seed": seed,
        "sha256": hashlib.sha256(
            (model or Path("models/receipt_invoice.onnx")).read_bytes()
        ).hexdigest(),
        "count": n,
        "fonts": {
            name: hashlib.sha256(
                Path(ImageFont.truetype(name, 21).path).read_bytes()
            ).hexdigest()
            for name in FONTS
        },
        "images": digest.hexdigest(),
        "totals": counts,
        "groups": groups,
        "failures": failures,
        "cpu_ms": np.round(np.percentile(elapsed, [50, 95]), 3).tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    report = run(args.seed, args.model)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    require(not report["failures"], "Есть ошибочные подтверждения")
