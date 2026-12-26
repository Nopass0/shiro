"""CPU profile on a fixed sample of the fictional Office Web training runs."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2

from bench.glyph_eval import stats
from shira.glyphs import (
    Glyphs,
    _boxes,
    _color_plane,
    _deduplicate,
    _describe_pixels,
    _glyphs,
    _gray,
    _tile,
)
from shira.icons import Icons


def profile(office, models):
    cv2.setNumThreads(1)
    old = Icons(models / "icons.onnx", threads=1)
    new = Glyphs(models)
    timings = defaultdict(list)
    counts = defaultdict(list)
    durations = []
    stages = (
        "legacy",
        "gray",
        "chroma",
        "regions",
        "normalization",
        "forward_with_priors",
        "sort_and_suppress",
    )
    for i in range(6):
        for n in (1, 12):
            frame = cv2.imread(str(office / f"train{i}" / f"{n:04d}.png"))
            if frame is None:
                raise FileNotFoundError("Office Web training frames not found")
            marks = [time.process_time_ns()]
            old_items = old(frame)
            marks.append(time.process_time_ns())
            gray = _gray(frame)
            marks.append(time.process_time_ns())
            plane = _color_plane(frame)
            marks.append(time.process_time_ns())
            boxes = _boxes(gray, plane)
            marks.append(time.process_time_ns())
            tiles = [_tile(gray, plane, b) for b in boxes]
            marks.append(time.process_time_ns())
            p, desc = _describe_pixels(new.net, tiles)
            marks.append(time.process_time_ns())
            items = _deduplicate(_glyphs(boxes, gray.shape, p, desc), 180)
            marks.append(time.process_time_ns())
            for stage, start, end in zip(stages, marks[:-1], marks[1:], strict=True):
                timings[stage].append((end - start) / 1e6)
            durations.append((marks[-1] - marks[1]) / 1e6)
            counts["legacy"].append(len(old_items))
            counts["regions"].append(len(boxes))
            counts["unique_tiles"].append(len({x.tobytes() for x in tiles}))
            counts["returned"].append(len(items))
    return {
        "scope": "Synthetic Office Web train0..5, frames 1 and 12 only. Excludes PNG decoding, model loading, OCR and ranker. Single-thread CPU time, one observation per image. No labels or actions.",
        "frames": len(durations),
        "latency_cpu_ms": {
            "glyphs": stats(durations),
            **{k: stats(v) for k, v in timings.items()},
        },
        "counts": {k: stats(v) for k, v in counts.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--office", type=Path, default=Path("/dev/shm/office-web"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, default=Path("reports/glyph-latency.json"))
    args = p.parse_args()
    report = profile(args.office, args.models)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report)
