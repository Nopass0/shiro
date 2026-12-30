"""Сравнение выбора строки по экрану с пустыми и ошибочными данными."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from integrations.office.receipt_grid import Intersections, anchors, checked_amount
from integrations.office.receipt_scan import Reader, photo_box, rectify, within

from .evaluate import identity, localized
from .grid import NEGATIVE, POSITIVE, page


def check(table, reader, policy):
    times = time.perf_counter_ns()
    actual, _, pos = reader.observation(
        table.pixels, table.label, code=table.key, photo=table.photo
    )
    elapsed = (time.perf_counter_ns() - times) * 1e-6
    result = {}
    detail = {"failure": actual.reason}
    if actual.amount is not None:
        result["shipping"] = (
            "moved_on_missing"
            if table.amount is None
            else "wrong_cell"
            if not localized(pos, table.box)
            else "wrong_value"
            if actual.amount != table.amount or actual.unit != table.unit
            else "correct"
        )
        detail.update(
            {"failure": None, "value": actual.amount, "unit": actual.unit, "box": pos}
        )
    image = within(table.pixels)
    inv = None
    if table.photo:
        q = reader.panel.find(image)
        if q is None:
            return result, detail, elapsed
        image, inv = rectify(image, q, 1440)
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    item = anchors(reader, g, table.label, table.key)
    site = item.region
    if not site:
        return result, detail, elapsed
    center = site.centered()
    ordered = site.ordered()
    learned = policy.choose(site)
    aligned = item.aligned()
    predicted = policy.choose(aligned) if aligned else None
    projected = aligned.centered() if aligned else None
    picks = {
        "center": center,
        "ranked": ordered,
        "center+guard": center if item.validated(center) else None,
        "ranked+guard": ordered if item.validated(ordered) else None,
        "learned": learned,
        "learned+guard": learned if item.validated(learned) else None,
        "aligned+guard": predicted if item.validated(predicted) else None,
        "projected+guard": projected if item.validated(projected) else None,
    }
    seen = {}
    for key, box in picks.items():
        if box is None:
            continue
        if box not in seen:
            seen[box] = checked_amount(reader, g, box)
        if not seen[box]:
            continue
        value, unit = seen[box]
        if not unit:
            continue
        ratio = np.array(box) / (list(g.shape[::-1]) * 2)
        mapped = photo_box(inv, ratio) if inv is not None else ratio
        actual = tuple(
            float(v) for v in np.array(mapped) * (list(table.pixels.shape[1::-1]) * 2)
        )
        result[key] = (
            "moved_on_missing"
            if table.amount is None
            else "wrong_cell"
            if not localized(actual, table.box)
            else "wrong_value"
            if value != table.amount or unit != table.unit
            else "correct"
        )
    return result, detail, elapsed


def series(seed, count, fresh=False, photo=False, *, debug=None):
    reader = Reader()
    file = Path("models/receipt_grid.npz")
    net = Intersections(file)
    hist = Counter()
    by_mode = {}
    method = {}
    fail = Counter()
    details = []
    times = []
    for i in range(count):
        mode = (POSITIVE + NEGATIVE)[i % (len(POSITIVE) + len(NEGATIVE))]
        table = page(seed + i, fresh=fresh, photo=photo, mode=mode)
        hist["required" if table.amount is not None else "negative"] += 1
        outcomes, detail, elapsed = check(table, reader, net)
        times.append(elapsed)
        for k, v in outcomes.items():
            method.setdefault(k, Counter())[v] += 1
        v = outcomes.get("shipping")
        by_mode.setdefault(mode, Counter())[v or "refused"] += 1
        if v and v != "correct":
            print("WRONG", seed + i, mode, v, detail, flush=True)
        if table.amount is not None and not v:
            fail[detail["failure"]] += 1
        if debug:
            details.append(
                {
                    "seed": seed + i,
                    "mode": mode,
                    "face": table.font,
                    "size": table.size,
                    "key": table.key,
                    "wanted": table.amount,
                    "box": table.box,
                    "actual": outcomes,
                    "detail": detail,
                    "elapsed": elapsed,
                }
            )
        if i % 100 == 99:
            print(i + 1, method.get("shipping", {}), fail, flush=True)
    if debug:
        Path(debug).write_text(json.dumps(details, ensure_ascii=False, default=float))
    return {
        "seed": seed,
        "count": count,
        "fresh": fresh,
        "photo": photo,
        "os": platform.system(),
        "models": {**identity(), "grid": hashlib.sha256(file.read_bytes()).hexdigest()},
        "population": hist,
        "results": method,
        "by_mode": by_mode,
        "misses": fail,
        "time_ms": [round(float(q), 3) for q in np.quantile(times, [0.5, 0.95, 0.99])],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, default=180)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--photo", action="store_true")
    p.add_argument("--debug", type=Path)
    p.add_argument("--require-safe", action="store_true")
    a = p.parse_args()
    data = series(a.seed, a.count, a.fresh, a.photo, debug=a.debug)
    a.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print(data["results"], data["time_ms"], data["misses"])
    if a.require_safe:
        answer = data["results"].get("shipping", {})
        if (
            set(answer) != {"correct"}
            or answer["correct"] * 5 < data["population"]["required"]
        ):
            raise SystemExit(
                "Ошибочное значение, не та ячейка или слишком мало прочитано"
            )
