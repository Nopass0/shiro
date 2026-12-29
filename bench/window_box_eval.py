"""Visible-checkbox diagnostics on the declared development split only."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from bench.window_dialog import MODELS, ROOT, Target, stats
from scripts.angled_ocr import capture
from shira.panel import UNIT
from shira.quick_ocr import QuickReader
from shira.read_target import Word
from shira.window_address import WindowAddress


class Original(QuickReader):
    """Previously deployed single-scale CTC, with the same region crops."""

    labels = QuickReader.read_all


def data():
    for i, source in enumerate(("nt", "wine")):
        folder = ROOT / "data/window-select" / source
        images = json.loads((folder / "training.json").read_text("utf8"))["splits"][
            "dev"
        ]
        for row in images:
            path = folder / f"dev{row['page']:03}.png"
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("unknown frame")
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            items = [Target(**r) for r in row["controls"] if r["kind"] == "check"]
            yield i, source, image, items


def grade(rows, items, back):
    result = Counter(windows=1, expected=len(items), returned=len(rows))
    assigned = set()
    for hit in rows:
        point = np.rint(
            cv2.perspectiveTransform(np.float32([[hit.point]]), back)[0, 0]
        ).astype(int)
        near = [t for t in items if t.contains(point)]
        if len(near) != 1 or near[0].index in assigned:
            result["extra"] += 1
            continue
        t = near[0]
        assigned.add(t.index)
        column = (t.index - 4) // 3
        checked = (t.index - 4) % 3 == (t.page + column) % 3
        same_state = checked == hit.checked
        seen = Word.parse(hit.text)
        expected = Word.parse(t.label)
        literal = seen.raw == expected.raw
        look = seen.look == expected.look and seen.digit == expected.digit
        result["inside"] += 1
        result["right_state"] += int(same_state)
        result["literal"] += int(literal)
        result["lookalike"] += int(look)
        result["recognized_and_state"] += int(look and same_state)
    result["missing"] = len(items) - len(assigned)
    result["all"] = int(
        result["recognized_and_state"] == len(items) and len(rows) == len(items)
    )
    return result


def evaluate():
    engine = WindowAddress(MODELS)
    original = Original(MODELS / "window_read.onnx", margin=12, span=372)
    updated = engine.ocr
    outcomes = {}
    timings = {}
    for i, source, image, items in data():
        seed = 328017 + i * 100 + items[0].page
        photo, p = capture(image, seed=seed, near=True)
        shape = np.float32(image.shape[1::-1])
        back = cv2.getPerspectiveTransform(
            np.float32(p * np.float32(photo.shape[1::-1])), UNIT * (shape - 1)
        )
        for angle in (False, True):
            pic = photo if angle else image
            for key, model in (("initial", original), ("adapted", updated)):
                name = "/".join((source, "projection" if angle else "raw", key))
                engine.ocr = model
                start = time.perf_counter_ns()
                rows = engine.scan(pic, photo=angle, aspect=float(shape[0] / shape[1]))
                elapsed = (time.perf_counter_ns() - start) / 1e6
                scores = grade(rows, items, back if angle else np.eye(3))
                outcomes.setdefault(name, Counter()).update(scores)
                timings.setdefault(name, []).append(elapsed)
                engine.clear()
    return {
        "split": "window-select/dev",
        "independent": False,
        "views": "One direct view and one simulated projection of every development frame",
        "models": {
            name: hashlib.sha256((MODELS / name).read_bytes()).hexdigest()
            for name in (
                "window_caption.onnx",
                "window_read.onnx",
                "window_box.npz",
                "window_panel.npz",
                "panel.onnx",
            )
        },
        "timings_ms": stats(timings),
        "scores": outcomes,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = evaluate()
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    for name, metrics in result["scores"].items():
        print(
            name, metrics["recognized_and_state"], metrics["expected"], metrics["extra"]
        )
