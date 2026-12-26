"""Compare visible text targeting on an audited convenience sample of 7 photos.

No examples in this sample are used in training. Measure on the original
photograph, including errors of the geometric projection. The human corner
condition only checks the effect of four manual clicks, not automation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from bench.panel import read
from scripts.open_puzzles import CC, digest
from shira.camera import Camera
from shira.panel import SIZE, Panel, photo_box, rectify
from shira.read_target import ReadTarget, normalized, similarity


def capture(photo, q, camera, fixed=0):
    if q is None:
        return [], None
    sides = np.linalg.norm((np.roll(q, -1, axis=0) - q) * photo.shape[1::-1], axis=1)
    screen, inv = rectify(
        photo, q, fixed or (1280 if max(sides[0], sides[2]) < 950 else 1600)
    )
    screen = cv2.addWeighted(
        screen, 1.65, cv2.GaussianBlur(screen, (5, 5), 1.05), -0.65, 0
    )
    return camera.read(screen, lambda: False), inv


def result(parts, query, model):
    if not model:
        needle = normalized(query)
        scored = sorted(
            ((similarity(needle, normalized(p[4])), p) for p in parts),
            key=lambda z: (z[0], z[1][5]),
            reverse=True,
        )
        hits = [p for s, p in scored if s >= 0.74 and p[5] >= 0.60]
    else:
        hits = [p for s, p in model.rank(query, parts) if s >= model.threshold]
    return hits[0] if hits else None


def check(point, target):
    _, x, y, r, b = target
    u, v = point
    return x <= u <= r and y <= v <= b


def run(a):
    cv2.setNumThreads(1)
    camera = Camera(Path(".local/models"), Path("models"))
    networks = {"previous": None, "learned": ReadTarget(a.ranker)}
    nets = {p.parent.name: Panel(p) for p in a.panels}
    labels = json.loads(Path("data/photo_labels.json").read_text("utf8"))
    credits = {}
    rows = {}
    for src, pic, target in read("test"):
        key = src["id"]
        if key not in labels:
            continue
        credits[key] = {k: src[k] for k in ("author", "url", "sha256")}
        w, h, items = labels[key]
        assert abs(w / h - pic.shape[1] / pic.shape[0]) < 0.01
        geos = {n: p.find(pic) for n, p in nets.items()}
        geos["manual"] = (target / SIZE).astype("f")
        for name, q in geos.items():
            start = time.perf_counter()
            parts, inv = capture(pic, q, camera, a.width)
            duration = round((time.perf_counter() - start) * 1000.0, 1)
            for mode, net in networks.items():
                trial = rows.setdefault(
                    name + "_" + mode,
                    {
                        "processed": 0,
                        "hits": 0,
                        "wrong": 0,
                        "missing": 0,
                        "rejected": 0,
                        "measurements": {},
                    },
                )
                trial["processed"] += len(items)
                shots = []
                if q is None:
                    trial["rejected"] += 1
                for item in items:
                    query = item[0]
                    p = result(parts, query, net)
                    if p is None:
                        trial["missing"] += 1
                        shots.append(None)
                        continue
                    l, t, r, b = photo_box(inv, p[:4])
                    pt = [round((l + r) * w / 2, 2), round((t + b) * h / 2, 2)]
                    hit = check(pt, item)
                    trial["hits" if hit else "wrong"] += 1
                    shots.append([int(hit), *pt])
                trial["measurements"][key] = {
                    "segments": len(parts),
                    "ms": duration,
                    "answers": shots,
                }
            print(key, name, len(parts), duration, flush=True)
    assert set(credits) == set(labels)
    detail = {
        "sample": "Open Images hand-picked readable labels. No interaction. No capture from a local webcam.",
        "license": CC,
        "credits": credits,
        "ranker": digest(a.ranker.read_bytes()),
        "panels": {p.parent.name: digest(p.read_bytes()) for p in a.panels},
        "width": a.width,
        "results": rows,
    }
    a.out.write_text(json.dumps(detail, indent=2, ensure_ascii=False) + "\n", "utf8")
    for n, t in rows.items():
        print(n, t["hits"], t["wrong"], t["missing"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--panels", nargs="+", type=Path, default=[Path("models/panel.onnx")]
    )
    p.add_argument("--ranker", type=Path, default=Path("models/read_target.npz"))
    p.add_argument("--out", type=Path, default=Path("reports/photo_targets.json"))
    p.add_argument("--width", type=int, default=0)
    run(p.parse_args())
