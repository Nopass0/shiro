"""Diagnostic sensitivity tests on known development dialogs only.

These perturbations operate on copies in memory. The fixture does not handle
any clicks. They are not a held-out or real camera evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from bench.window_dialog import ROOT, Target, locked
from shira.window_control import WindowControl
from shira.window_features import field_boxes
from shira.window_control import edit_boxes


def cases(frame, tasks):
    yield "original", frame, 1, 1
    h, w = frame.shape[:2]
    for name, ratio in (("dpi_125", 1.25), ("down_80", 0.8)):
        im = cv2.resize(frame, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_LINEAR)
        yield name, im, im.shape[1] / w, im.shape[0] / h
    buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])[1]
    yield "jpeg82", cv2.imdecode(buf, cv2.IMREAD_COLOR), 1, 1
    # Remove only the toolbar, preserving field captions and UI clutter.
    top = max(t.box[3] for t in tasks if t.kind == "arrow") + 6
    yield "no_arrows", frame[top:], 1, 1
    # Two visible copies make even a perfect match ambiguous.
    yield "duplicated", np.tile(frame, (1, 2, 1)), 1, 1


def count_fields(frame, tasks):
    h, w = frame.shape[:2]
    count = [0, 0, 0]
    for i, method in enumerate((field_boxes, edit_boxes), 1):
        rect = np.asarray(method(frame)).reshape(-1, 4)
        centers = np.rint((rect[:, :2] + rect[:, 2:]) * 0.5 * [w, h]).astype(int)
        count[i] = sum(any(t.contains(p) for p in centers) for t in tasks if t.entry)
    count[0] = sum(t.entry for t in tasks)
    return count


def bench(folder):
    engine = WindowControl(ROOT / "models")
    meta = json.loads((folder / "training.json").read_text(encoding="utf-8"))
    report = {}
    totals = np.zeros(3, np.int64)
    for page in meta["splits"]["dev"]:
        file = folder / f"dev{page['page']:03d}.png"
        frame = cv2.imdecode(np.fromfile(file, dtype=np.uint8), cv2.IMREAD_COLOR)
        tasks = [Target(**obj) for obj in page["controls"]]
        totals += count_fields(frame, tasks)
        for case, im, sx, sy in cases(frame, tasks):
            engine.clear()
            for task in tasks:
                kind = "input" if task.entry else task.kind
                if kind == "button" or (case == "no_arrows" and kind != "arrow"):
                    continue
                row = report.setdefault(case, {}).setdefault(
                    kind, {"n": 0, "offered": 0, "correct": 0}
                )
                row["n"] += 1
                hint = engine.suggest(im, task.instruction())
                if hint is None:
                    continue
                row["offered"] += 1
                if case not in ("no_arrows", "duplicated") and task.contains(
                    (hint.point[0] / sx, hint.point[1] / sy)
                ):
                    row["correct"] += 1
    report["inputs"] = {
        "n": int(totals[0]),
        "original_detector": int(totals[1]),
        "extra_detector": int(totals[2]),
    }
    return report


def main(output):
    cv2.setNumThreads(1)
    report = {
        "freeze": locked(),
        "split": "dev",
        "type": "offline sensitivity, no clicks or real camera",
        "negative_cases": ["no_arrows", "duplicated"],
    }
    for name, folder in (("Windows", "nt"), ("Wine", "wine")):
        report[name] = bench(ROOT / "data/window-control" / folder)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args().output)
