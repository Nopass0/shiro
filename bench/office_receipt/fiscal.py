"""Выдуманные фрагменты печати с тестовым кодом. Фискальные реквизиты фиктивны."""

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

from integrations.office.receipt_qr import extract, match
from integrations.office.receipt_scan import Reader

from .paper import synthetic

GOOD = ("normal", "side", "angled", "faint", "payment", "perspective")
BAD = (
    "no_code",
    "duplicate_code",
    "broken_stamp",
    "code_off",
    "op",
    "link",
    "duplicate_label",
    "minus",
    "bad_decimal",
    "empty",
    "wrong_label",
    "subtotal",
    "item",
    "payment_mismatch",
    "two_items",
    "hidden_total",
    "low_prices",
    "prepaid",
    "two_payments",
    "double_stamp",
    "other_code",
    "subtotal_only",
    "before_discount",
    "card_debt",
    "prepayment",
    "split_tender",
    "near_totals",
    "tax_row",
    "balance_only",
    "coupon",
    "bad_decimal_paid",
)
TRIALS = GOOD + BAD
MISLEADING = {
    "subtotal_only": ("ПОДЫТОГ", "СДАЧА"),
    "before_discount": ("ИТОГ ДО СКИДКИ", "СКИДКА"),
    "card_debt": ("ЗАЛОГ", "ДОЛГ ПО КАРТЕ"),
    "prepayment": ("ПРЕДОПЛАТА", "АВАНС"),
    "split_tender": ("БОНУСНЫМИ", "СЕРТИФИКАТ"),
    "near_totals": ("ИТОГИ", "ИТОГ НДС"),
    "tax_row": ("ИТОГО БЕЗ НДС", "НДС"),
    "balance_only": ("ОСТАТОК", "СДАЧА"),
    "coupon": ("СУММА СКИДКИ", "КУПОН"),
}


def generate(stamp):
    bits = cv2.QRCodeEncoder_create().encode(stamp)
    border = np.pad(bits, 5, constant_values=255)
    return cv2.cvtColor(
        cv2.resize(border, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST),
        cv2.COLOR_GRAY2BGR,
    )


def stamp(cents):
    # В учебном маркере поля fn, i и fp намеренно нулевые.
    return f"t=20260218T2033&s={cents // 100}.{cents % 100:02d}&fn=0000000000000000&i=0&fp=0&n=1"


def alter(frame, case, value):
    """Изолируем возможную путаницу нужной суммы с ценой и сдачей."""
    mask = frame.copy()
    if case in ("payment", "hidden_total", "low_prices", "prepaid", "two_payments"):
        mask[434:507] = 248
    image = Image.fromarray(mask)
    draw = ImageDraw.Draw(image)
    w = image.width

    def field(y, name, amount):
        draw.rectangle((12, y - 23, w - 12, y + 22), fill=(248, 248, 248))
        font = ImageFont.truetype("assets/fonts/NotoSans-Bold.ttf", 24)
        draw.text((29, y), name, font=font, fill=(18, 18, 18), anchor="lm")
        draw.text(
            (w - 29, y),
            f"{amount // 100}.{amount % 100:02}",
            font=font,
            fill=(18, 18, 18),
            anchor="rm",
        )

    if case in ("payment", "payment_mismatch", "bad_decimal_paid"):
        field(537, "БЕЗНАЛИЧНЫМИ", value + (case == "payment_mismatch"))
    if case in ("two_items", "hidden_total"):
        field(142, "Книги", 2303)
        field(198, "Справочник", 2303)
    if case == "hidden_total":
        field(537, "СДАЧА", 2303)
    if case == "low_prices":
        field(474, "Альбом", 2303)
        field(537, "Набор", 2303)
    if case == "prepaid":
        field(474, "АВАНС", 2303)
        field(537, "ПРЕДОПЛАТА", 2303)
    if case == "two_payments":
        field(474, "НАЛИЧНЫМИ", value)
        field(537, "КАРТОЙ", value + 100)
    if case in MISLEADING:
        for y, left in zip((474, 537), MISLEADING[case], strict=True):
            field(y, left, value)
    return np.asarray(image)


def draw(seed, case, value=None):
    if case not in TRIALS:
        raise ValueError("Неизвестный тип")
    rng = random.Random(seed)
    if value is None:
        value = rng.randint(10001, 892126)
    paper_type = {
        "duplicate_label": "duplicate",
        "minus": "discount",
        "bad_decimal": "decimal",
        "bad_decimal_paid": "decimal",
        "empty": "missing",
        "faint": "thin",
        "wrong_label": "wrong_label",
    }.get(case, "clear")
    frame, _ = synthetic(seed, paper_type, value)
    frame = alter(frame, case, value)
    source = value
    if case in ("code_off", "payment_mismatch"):
        source += 1
    if case == "subtotal":
        source += 1999
    if case in ("item", "two_items", "hidden_total", "low_prices", "prepaid"):
        source = 2303
    text = stamp(source)
    if case == "broken_stamp":
        text = text.replace("0218", "0230")
    if case == "op":
        text = text[:-1] + "2"
    if case == "link":
        text = "https://invalid.example/" + text
    code = generate(text)
    h, w = code.shape[:2]
    band = np.full((h + 48, frame.shape[1], 3), 248, np.uint8)
    if case != "no_code":
        x = rng.randint(30, band.shape[1] - w - 30)
        if case in ("duplicate_code", "double_stamp", "other_code"):
            x = 23
            second = generate(
                "https://invalid.example/"
                if case == "other_code"
                else stamp(value + 99 if case == "duplicate_code" else value)
            )
            y = band.shape[1] - second.shape[1] - 23
            band[18 : 18 + second.shape[0], y : y + second.shape[1]] = second
        band[18 : 18 + h, x : x + w] = code
    out = np.concatenate([frame, band])
    if case == "side":
        out = np.ascontiguousarray(np.rot90(out, rng.choice([1, 2, 3])))
    elif case == "angled":
        h, w = out.shape[:2]
        pad = 92
        out = cv2.copyMakeBorder(
            out, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(64, 64, 64)
        )
        h, w = out.shape[:2]
        mat = cv2.getRotationMatrix2D(
            (w / 2, h / 2), rng.uniform(2.9, 8.5) * rng.choice((-1, 1)), 1
        )
        out = cv2.warpAffine(out, mat, (w, h), borderValue=(64, 64, 64))
    elif case == "perspective":
        h, w = out.shape[:2]
        x, y = rng.randint(25, 56), rng.randint(9, 18)
        a = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        b = np.float32([[x, y], [w - x, y + 3], [w - 5, h - 5], [5, h - 5 - y]])
        out = cv2.warpPerspective(
            out, cv2.getPerspectiveTransform(a, b), (w, h), borderValue=(64, 64, 64)
        )
    return out, value if case in GOOD else None


def evaluate(seed, cases):
    if not 1 <= cases <= 100:
        raise ValueError("Размер оценки")
    reader = Reader()
    profiles = {case: Counter() for case in TRIALS}
    latency = []
    for n in range(cases):
        for j, case in enumerate(TRIALS):
            screen, expected = draw(seed + len(TRIALS) * n + j, case)
            t = time.perf_counter_ns()
            code = extract(screen)
            result, _ = match(reader, screen, code)
            latency.append((time.perf_counter_ns() - t) * 1e-6)
            r = profiles[case]
            r["n"] += 1
            if result.amount is None:
                r["refused"] += 1
                r[result.reason] += 1
            elif result.amount == expected and not result.unit:
                r["correct"] += 1
            else:
                r["wrong"] += 1
        print("Испытаний", len(latency), flush=True)
    return {
        "seed": seed,
        "cases": cases,
        "model_sha256": hashlib.sha256(
            Path("models/receipt_thermal.onnx").read_bytes()
        ).hexdigest(),
        "roles_sha256": hashlib.sha256(
            Path("models/receipt_payment.onnx").read_bytes()
        ).hexdigest(),
        "runs": profiles,
        "median_ms": round(statistics.median(latency), 2),
    }


def safe(data):
    n = data["cases"]
    profiles = data["runs"]
    if n < 1 or set(profiles) != set(TRIALS):
        return False
    for case, r in profiles.items():
        correct = r.get("correct", 0)
        refused = r.get("refused", 0)
        if r["n"] != n or r.get("wrong") or correct + refused != n:
            return False
        if case in GOOD:
            if correct * 2 < n:
                return False
        elif refused != n:
            return False
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--cases", type=int, default=4)
    a = p.parse_args()
    report = evaluate(a.seed, a.cases)
    a.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    if not safe(report):
        raise SystemExit("Лишняя сумма, пропуски или неподтверждённая проверка")
