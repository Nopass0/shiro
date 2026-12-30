"""Сверка по полной сумме, валюте и локализации на исходном, в том числе косом, фото."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np

from integrations.office.receipt_scan import CURRENCIES, Reader

from .scene import FONTS, HELD, bill, font


def identity():
    return {
        p: hashlib.sha256((Path("models") / p).read_bytes()).hexdigest()
        for p in (
            "receipt_words.onnx",
            "receipt_invoice.onnx",
            "window_caption.onnx",
            "window_table.onnx",
            "window_numbers.onnx",
            "window_panel.npz",
            "panel.onnx",
        )
    }


def localized(box, expected):
    if box is None or expected is None:
        return False
    x, t, r, b = box
    l, y, end, stop = expected
    if not (l <= (x + r) / 2 <= end and y <= (t + b) / 2 <= stop):
        return False
    width = max(0, min(end, r) - max(x, l))
    height = max(0, min(stop, b) - max(t, y))
    intersection = width * height
    return intersection >= 0.5 * (end - l) * (stop - y) and intersection >= 0.40 * (
        r - x
    ) * (b - t)


def stats(reader, seed, n, photo=False, fresh=False):
    counts = Counter()
    reasons = Counter()
    elapsed = []
    failed = []
    for k in range(n):
        case = bill(seed + k, photo=photo, fresh=fresh)
        start = time.perf_counter_ns()
        result, _, box = reader.observation(case.pixels, case.query, photo=photo)
        elapsed.append((time.perf_counter_ns() - start) * 1e-6)
        answer = result.amount
        expected = case.amount
        positive = expected is not None
        unit = CURRENCIES.get(case.unit, "")
        same = (
            positive
            and answer == expected
            and result.unit == unit
            and bool(localized(box, case.box))
        )
        counts["displayed"] += positive
        counts["correct"] += same
        counts["ambiguous"] += not positive
        counts["rejected"] += not positive and answer is None
        counts["wrong"] += answer is not None and not same
        if not same and (positive or answer is not None):
            reasons[result.reason] += 1
            failed.append([seed + k, case.mode, result.reason])
    return {
        "seed": seed,
        "n": n,
        "camera": photo,
        "fresh_fonts": fresh,
        **counts,
        "miss_reason": dict(reasons),
        "failure_info": failed,
        "latency_ms": dict(
            zip(
                ("median", "p95", "max"),
                np.round(np.percentile(elapsed, [50, 95, 100]), 2).tolist(),
                strict=True,
            )
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, default=192)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--ablate", action="store_true")
    p.add_argument("--require-safe", action="store_true")
    a = p.parse_args()
    report = {
        "models": identity(),
        "platform": platform.system(),
        "fonts": {
            face: hashlib.sha256(Path(font(face, 25).path).read_bytes()).hexdigest()
            for face in (HELD if a.fresh else FONTS)
        },
        "runs": [],
    }
    modes = [(False, False), (True, False)] if a.ablate else []
    for learned, selective in [*modes, (True, True)]:
        reader = Reader(learned=learned, selective=selective)
        for photo in (False, True):
            record = stats(reader, a.seed, a.count, photo=photo, fresh=a.fresh)
            record["label_classifier"] = learned
            record["selective"] = selective
            report["runs"].append(record)
            print({k: v for k, v in record.items() if k != "failure_info"}, flush=True)
            a.output.write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
            )
    if a.require_safe and any(
        r["wrong"]
        or r["displayed"] == 0
        or r["ambiguous"] == 0
        or r["rejected"] != r["ambiguous"]
        or r["correct"] * 2 < r["displayed"]
        for r in report["runs"]
        if r["selective"]
    ):
        raise SystemExit("Есть неверный ответ или распознано меньше половины сумм")


if __name__ == "__main__":
    main()
