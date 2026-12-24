"""ScreenSpot-v2. Extract predictions without access to target rectangles."""

from __future__ import annotations

import argparse
import collections
import json
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

from shira.language import Element
from shira.ocr import OCR
from shira.policy import Policy


def tasks(raw):
    return [
        x
        for x in json.loads((raw / "screenspot.json").read_text())
        if x["data_source"] == "windows"
    ]


def read_image(archive, name):
    return cv2.imdecode(
        np.frombuffer(archive.read("screenspotv2_image/" + name), np.uint8),
        cv2.IMREAD_COLOR,
    )


def cache_ocr(raw, cache, models, side):
    cv2.setNumThreads(1)
    ocr = OCR(models)
    cache.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(raw / "screenspot.zip") as z:
        for i, name in enumerate(
            sorted(set(row["img_filename"] for row in tasks(raw)))
        ):
            path = cache / (name + ".json")
            if path.exists():
                continue
            image = read_image(z, name)
            t = time.perf_counter()
            els = ocr(image, side)
            elapsed = (time.perf_counter() - t) * 1000
            path.write_text(
                json.dumps(
                    dict(
                        h=image.shape[0],
                        w=image.shape[1],
                        ms=elapsed,
                        nodes=[e.json() for e in els],
                    ),
                    ensure_ascii=False,
                )
            )
            if i % 15 == 0:
                print("ocr", i, len(els), round(elapsed, 2), flush=True)


def point_inside(row, point):
    if point is None:
        return False
    x, y, w, h = row["bbox"]
    u, v = point
    return x <= u < x + w and y <= v < y + h


def evaluate(raw, cache, policy):
    rows = tasks(raw)
    counts = collections.Counter()
    hits = collections.Counter()
    oracle = collections.Counter()
    times = {}
    answers = []
    for r in rows:
        name = r["img_filename"]
        d = json.loads((cache / (name + ".json")).read_text())
        w, h = d["w"], d["h"]
        times[name] = d["ms"]
        nodes = [Element(**node) for node in d["nodes"]]
        query = r["instruction"]
        idx, conf = policy.point(query, nodes)

        def center(el):
            x1, y1, x2, y2 = el.box
            return [round((x1 + x2) * w * 0.5), round((y1 + y2) * h * 0.5)]

        point = center(nodes[idx]) if idx is not None else None
        answer = point_inside(r, point)
        tag = r["data_type"]
        counts[tag] += 1
        hits[tag] += int(answer)
        oracle[tag] += int(any(point_inside(r, center(n)) for n in nodes))
        answers.append(
            dict(
                img=name,
                task=query,
                prediction=point,
                hit=answer,
                label=nodes[idx].label if idx is not None else None,
            )
        )
    return dict(
        images=len(times),
        count=dict(counts),
        hits=dict(hits),
        oracle=dict(oracle),
        correct=sum(hits.values()),
        total=len(rows),
        p50_ms=float(np.median(list(times.values()))),
        p95_ms=float(np.percentile(list(times.values()), 95)),
    ), answers


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--side", type=int, default=1280)
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--models", type=Path, default=Path(".local/models"))
    p.add_argument("--report", type=Path, default=Path("reports/screen_ocr.json"))
    a = p.parse_args()
    cache = Path("data/cache") / ("screen" + str(a.side))
    cache_ocr(a.raw, cache, a.models, a.side)
    result, answers = evaluate(a.raw, cache, Policy("models/policy.npz"))
    (cache / "decisions.json").write_text(
        json.dumps(answers, ensure_ascii=False, indent=1)
    )
    print(result)
    a.report.write_text(json.dumps(result, indent=2) + "\n")
