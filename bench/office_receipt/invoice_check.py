"""Метки извлекаются из печатной формы для проверки после чтения пикселей.
В строке запроса только заголовок. Печатная сумма и координаты не входят в запрос.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdf

from bench.office_mail_verify import check
from integrations.office.receipt_scan import Reader

from .evaluate import identity, localized
from .invoice_forms import (
    MODEL,
    REVISION,
    SOURCE,
    STYLES,
    VARIANTS,
    convert,
    form,
    inputs,
)


def answer_box(design, text, scale, top):
    length = text.count_chars()
    source = text.get_text_range(0, length)
    check(len(source) == length, "PDF содержит ненаблюдаемые символы")
    matches = list(
        re.finditer(
            r"(?m)^[ \t]*"
            + re.escape(design.title)
            + r":\s*("
            + r"\s+".join(map(re.escape, design.printed.split()))
            + r")",
            source,
        )
    )
    check(
        len(matches) == (2 if design.mode == "duplicate" else 1),
        "Строка с напечатанной суммой потеряна",
    )
    if len(matches) > 1:
        return None
    idx = matches[0]
    boxes = [
        text.get_charbox(i) for i in range(*idx.span(1)) if not source[i].isspace()
    ]
    a, b, c, d = zip(*boxes, strict=True)
    return tuple(v * scale for v in (min(a), top - max(d), max(c), top - min(b)))


def page(design, folder, limit=1720):
    with pdf.PdfDocument(folder / (design.ident + ".pdf")) as doc:
        check(len(doc) == 1, "Ожидалась одна страница")
        source = doc[0]
        width, height = source.get_size()
        scale = limit / max(height, width)
        image = source.render(scale=scale).to_numpy().copy()
        check(
            image.ndim == 3 and image.shape[2] == 3 and max(image.shape) <= limit + 1,
            "Ошибка рендера",
        )
        target = answer_box(design, source.get_textpage(), scale, height)
    return image, target


def decide(result, box, design, target):
    if target is None or not design.unit:
        return "false_positive" if result.amount is not None else "refused"
    if result.amount is None:
        return "missed"
    if not localized(box, target):
        return "wrong_position"
    if result.amount != design.value or result.unit != design.unit:
        return "wrong_value"
    return "correct"


def truth(read, observed, design, target):
    status = decide(read, observed, design, target)
    return {
        "kind": design.layout,
        "mode": design.mode,
        "supported": bool(design.unit),
        "id": design.ident,
        "status": status,
        "reason": read.reason,
        "unit_present": bool(read.unit),
    }


def observe(reader, design, pixels, target):
    before = time.process_time_ns()
    result, _, observed = reader.observation(pixels, design.title)
    elapsed = (time.process_time_ns() - before) / 1e6
    return {
        **truth(result, observed, design, target),
        "cpu_ms": round(elapsed, 2),
        "pixels": hashlib.sha256(pixels.tobytes()).hexdigest(),
    }


def summary(rows):
    out = {
        k: dict(Counter(row["status"] for row in rows if row["kind"] == k))
        for k in STYLES
    }
    out["all"] = dict(Counter(row["status"] for row in rows))
    out["unsupported_unit"] = dict(
        Counter(row["status"] for row in rows if not row["supported"])
    )
    out["modes"] = {
        k: dict(Counter(row["status"] for row in rows if row["mode"] == k))
        for k in VARIANTS
        if any(row["mode"] == k for row in rows)
    }
    out["p50_ms"] = round(float(np.median([row["cpu_ms"] for row in rows])), 2)
    out["p95_ms"] = round(float(np.percentile([row["cpu_ms"] for row in rows], 95)), 2)
    out["reasons"] = dict(Counter(row["reason"] for row in rows))
    return out


def test_set(root, rows, modes, soffice, reader):
    for variant in modes:
        for style in STYLES:
            material = [form(x, i, style, variant) for i, x in enumerate(rows)]
            folder = root / f"{variant}-{style}"
            convert(folder, material, soffice)
            for sheet in material:
                pixels, box = page(sheet, folder)
                yield observe(reader, sheet, pixels, box)
            print(style, variant, len(material), flush=True)


def run(args, root):
    cv2.setNumThreads(1)
    material = inputs(args.split, args.cache)
    reader = Reader()
    modes = VARIANTS if args.variants else VARIANTS[:1]
    rows = list(test_set(root, material, modes, args.soffice, reader))
    check(
        len(rows) == len(STYLES) * len(modes) * len(material),
        "Не все страницы рассмотрены",
    )
    result = summary(rows)
    packet = {
        "dataset": MODEL,
        "revision": REVISION,
        "source": SOURCE[args.split][0],
        "split": args.split,
        "forms": len(material),
        "images": len(rows),
        "weights": identity(),
        "scores": result,
        "cases": rows,
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)
    with args.output.open("x", encoding="utf8") as out:
        out.write(json.dumps(packet, ensure_ascii=False, indent=2) + "\n")
    if args.require_safe:
        for mode, tally in result["modes"].items():
            check(
                set(tally) == {"refused"}
                if mode == "duplicate"
                else set(tally).issubset({"correct", "missed", "refused"})
                and tally.get("correct", 0) > 0,
                "Лишнее принятие или неверный итог",
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=SOURCE, default="development")
    p.add_argument("--cache", type=Path)
    p.add_argument("--forms", type=Path)
    p.add_argument("--variants", action="store_true")
    p.add_argument("--require-safe", action="store_true")
    p.add_argument("--soffice", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.forms is not None:
        run(args, args.forms)
    else:
        with tempfile.TemporaryDirectory(prefix="bill-reading-") as tmp:
            run(args, Path(tmp))


if __name__ == "__main__":
    main()
