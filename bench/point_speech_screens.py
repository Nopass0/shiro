"""Synthetic menus rendered without a reference to the correct label in the UI.

The engine only sees pixels. The shuffled cell map is for evaluation. A miss
includes unreadable cells. Failures to reject are counted even when caused
by a missed duplicate in the detector. Audio is matched across conditions.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bench.point_speech_data import HOME
from bench.point_speech_fit import displays, metrics
from shira.point_speech import PointSpeech, request
from shira.spoken_screen import candidates, rank
from shira.watch import Watch, private

FONTS = (
    ("dejavu/DejaVuSans.ttf", 18),
    ("liberation/LiberationSans-Regular.ttf", 17),
    ("open-sans/OpenSans-Regular.ttf", 20),
    ("liberation/LiberationSans-Bold.ttf", 16),
)


@functools.lru_cache(maxsize=4)
def font(idx):
    name, size = FONTS[idx]
    return ImageFont.truetype(f"/usr/share/fonts/truetype/{name}", size)


def menu(words, seed):
    variant = seed % len(FONTS)
    dark = variant in (1, 2)
    color, box, ink, line = (
        ("#1e2636", "#293346", "#f1f5fd", "#38465a")
        if dark
        else ("#e8edf3", "#ffffff", "#1a2d45", "#d1dbe8")
    )
    count = max(5, (len(words) + 2) // 3)
    w, h = 944, 25 + 91 * count
    m = Image.new("RGB", (w, h), color)
    p = ImageDraw.Draw(m)
    cells = []
    indices = np.random.default_rng(5507 + seed).permutation(3 * count)
    for idx, s in zip(indices, words):
        col, row = int(idx % 3), int(idx // 3)
        x, y = 16 + col * 306, 16 + row * 91
        r, b = x + 297, y + 80
        p.rounded_rectangle((x, y, r, b), radius=9, fill=box, outline=line, width=1)
        text = s.capitalize()
        f = font(variant)
        assert p.textlength(text, font=f) < r - x - 8, text
        if seed % 3:
            p.text((x + 13, y + 38), text, anchor="lm", font=f, fill=ink)
        else:
            p.text((x + 148, y + 38), text, anchor="mm", font=f, fill=ink)
        cells.append([x / w, y / h, r / w, b / h])
    return np.ascontiguousarray(np.asarray(m)[:, :, ::-1]), cells


def index_of(point, cells):
    x, y, r, b = point[:4]
    cx, cy = (x + r) / 2, (y + b) / 2
    for j, (lft, top, right, bottom) in enumerate(cells):
        if lft < cx < right and top < cy < bottom:
            return j
    return len(cells)


def percentiles(v):
    return np.percentile(v, [50, 95, 99, 100]).round(3).tolist() if v else []


def assess(root, net, part, dest, paired=False):
    import cv2

    cv2.setNumThreads(1)
    watch = Watch(Path("models"), None)
    scores, raw = None, ""
    previous = None
    times, lat, count = [], [], []
    results, hits, exact, symbolic = [], [], [], []
    selected = []
    dest.mkdir(parents=True, exist_ok=True)
    for i, spec, mode, names, target in displays(part, paired=paired):
        if previous != i:
            with np.load(root / part / f"{i:05d}.npz", allow_pickle=False) as f:
                assert str(f["spec"]) == json.dumps(spec)
                scores = f["scores"].astype("f")
                raw = str(f["raw"])
            previous = i
        frame, cells = menu(names, i)
        gold = {"target": target, "group": mode, "cue": spec[3], "id": i}
        saw = -1
        direct = -1
        ideal = -1
        word = request(raw)
        if word is not None and scores.size:
            t = time.thread_time_ns()
            parts = watch.index(frame)
            items = (
                candidates(parts) if watch.index.complete and not private(parts) else []
            )
            u = time.thread_time_ns()
            answer = rank(net, raw, scores, items)
            duration = time.thread_time_ns()
            times.append((u - t) / 1e6)
            lat.append((duration - u) / 1e6)
            count.append(len(items))
            assert not answer["unique"] and not answer["safe"] and answer["hint"]
            saw = index_of(answer["bbox"], cells) if answer["found"] else -1
            match = [item for item in items if item[4] == word[1]]
            if len(match) == 1 and match[0][5] >= 0.72:
                direct = index_of(match[0], cells)
            alt = net.pick(raw, scores, names)
            ideal = alt[0] if alt else -1
            if any(
                (
                    saw >= 0 and saw != target,
                    direct != saw,
                    target >= 0 and ideal != saw,
                    i % 25 == 1,
                )
            ):
                selected.append(
                    {
                        **gold,
                        "said": spec[4],
                        "heard": raw,
                        "index": saw,
                        "direct": direct,
                        "ideal": ideal,
                        "names": names,
                        "items": [
                            (p[4], round(float(p[5]), 3), index_of(p, cells))
                            for p in items
                        ],
                        "bbox": answer["bbox"],
                    }
                )
        results.append(gold)
        hits.append(saw)
        exact.append(direct)
        symbolic.append(ideal)
    (dest / (part + "-inspect.json")).write_text(
        json.dumps(selected, ensure_ascii=False, indent=2)
    )
    return {
        "metrics": {
            name: {
                (group or "all"): metrics(results, values, group)
                for group in (None, *sorted({x["group"] for x in results}))
            }
            for name, values in (
                ("ideal", symbolic),
                ("literal_ocr", exact),
                ("learned_ocr", hits),
            )
        },
        "ocr_ms": percentiles(times),
        "decision_ms": percentiles(lat),
        "labels": percentiles(count),
        "frames": len(count),
        "total": len(results),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="+", choices=["dev", "test", "new"])
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--root", type=Path, default=HOME)
    parser.add_argument("--weights", type=Path, default=Path("models/point_speech.npz"))
    parser.add_argument("--output", type=Path, default=HOME / "screens")
    args = parser.parse_args()
    model = PointSpeech(args.weights)
    data = {
        "weights": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "ocr": hashlib.sha256(Path("models/display.onnx").read_bytes()).hexdigest(),
        "fonts": FONTS,
        "paired": args.paired,
    }
    for part in args.parts:
        row = assess(args.root, model, part, args.output, args.paired)
        print(part, row, flush=True)
        data[part] = row
        (args.output / "screens.json").write_text(json.dumps(data, indent=2) + "\n")
