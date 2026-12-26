"""Independent aggregate transfer test on two public ScreenSpot-Pro groups.

Downloads are opt-in, anonymous, and limited to the selected public records.
No screenshots, annotations, per-query results or URLs appear in the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

from bench.glyph_eval import center, old_box, stats
from bench.glyph_scenes import inside
from shira.glyph_dense import dense_candidates
from shira.glyphs import Glyphs
from shira.icons import Icons
from shira.policy import Policy

REPO = "likaixin/ScreenSpot-Pro"
REV = "210e78d3844251110bff86c95835ebd37a6930fa"
ANNOTATIONS = {
    "blender_windows": (
        "blender_windows",
        "4cfa940040f129dd1c4b1209972fb0ac6f0b5af0ee5d5ea167a34465834673c8",
    ),
    "windows_common_windows": (
        "common_windows",
        "ddc8a84edfcbb98ff00cdbfcaa196badaa672b77d843cca07d274f49598d5c15",
    ),
}
EXPECTED = {"blender_windows": 15, "windows_common_windows": 47}
MAX_BYTES = 90_000_000
IMAGE_DIGEST = "fbe82925b0d29343631cf702c9345bda9a24822a51cd254e89f50c63c9df7788"
SOURCE = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _fetch(http, url, limit):
    for attempt in range(3):
        try:
            with http.get(url, stream=True, timeout=(12, 40)) as r:
                if r.status_code != 200:
                    raise OSError(f"Status {r.status_code}")
                out = bytearray()
                for part in r.iter_content(512 * 1024):
                    if len(part) + len(out) > limit:
                        raise ValueError("Unexpected response length")
                    out.extend(part)
                return bytes(out)
        except OSError:
            if attempt == 2:
                raise OSError("Public source unavailable") from None
            time.sleep(1 + attempt)
    raise RuntimeError


def material(cache, download):
    def source(key, name, expected, limit):
        file = cache / key
        if file.is_file():
            data = file.read_bytes()
        elif download:
            data = _fetch(http, SOURCE + quote(name, safe="/"), limit)
        else:
            raise FileNotFoundError("Supply a local cache or pass --download")
        if len(data) > limit or _sha(data) != expected:
            raise ValueError("Unverified file")
        if not file.exists():
            file.write_bytes(data)
        return data

    http = None
    if download:
        import requests

        http = requests.Session()
        http.auth = lambda request: request
        cache.mkdir(exist_ok=True, parents=True)
    meta = cache / "metadata.json"
    if meta.is_file():
        info = json.loads(meta.read_bytes())
    elif download:
        api = f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true"
        info = json.loads(_fetch(http, api, 4_000_000))
        meta.write_text(json.dumps(info, separators=(",", ":")), encoding="utf-8")
    else:
        raise FileNotFoundError("Supply a local cache or pass --download")
    if info["sha"] != REV or info["cardData"]["license"] != "mit":
        raise ValueError("Unexpected public dataset revision or license")
    files = {p["rfilename"]: p for p in info["siblings"]}
    results = []
    size = 0
    for group, (folder, expected) in ANNOTATIONS.items():
        ann = source(group + ".json", f"annotations/{group}.json", expected, 80_000)
        subset = [
            v
            for v in json.loads(ann)
            if v["platform"] == "windows" and v["ui_type"] == "icon"
        ]
        if len(subset) != EXPECTED[group]:
            raise ValueError("Unexpected icon task count")
        for v in subset:
            name = v["img_filename"]
            if name.split("/")[:-1] != [folder] or not name.endswith(".png"):
                raise ValueError("Unexpected image path")
            path = "images/" + name
            row = files[path]
            signature = row["lfs"]["sha256"]
            if not re.fullmatch(r"[0-9a-f]{64}", signature):
                raise ValueError("Invalid file digest")
            expected_bytes = row["size"]
            size += expected_bytes
            if size > MAX_BYTES or not 10_000 <= expected_bytes <= 12_000_000:
                raise ValueError("Unexpected data volume")
            data = source(signature + ".png", path, signature, expected_bytes)
            results.append((group, data, v))
        print(group, len(subset), size, flush=True)
    if http:
        http.close()
    if (
        _sha(b"".join(hashlib.sha256(data).digest() for _, data, _ in results))
        != IMAGE_DIGEST
    ):
        raise ValueError("Image set does not match the fixed transfer benchmark")
    return results


def _rank(baseline, policy, engine, frame, query, scale):
    h, w = frame.shape[:2]

    def project(points):
        return [(x / scale, y / scale) for x, y in points]

    start = time.process_time_ns()
    nodes = [v for v, _ in baseline(frame)]
    duration = (time.process_time_ns() - start) * 1.0e-6
    old = project([center(old_box(v, w, h)) for v in nodes])
    i, _ = policy.point(query, nodes)
    yield "legacy", old, ([old[i]] if i is not None else []), duration
    for name in ("default", "dense"):
        start = time.process_time_ns()
        items = engine(frame) if name == "default" else dense_candidates(engine, frame)
        duration = (time.process_time_ns() - start) * 1.0e-6
        candidates = project([g.point for g in items])
        ranked = project([g.point for _, g in engine.rank(query, items)])
        yield name, candidates, ranked, duration


def compare(rows, models):
    baseline = Icons(models / "icons.onnx", threads=1)
    engine = Glyphs(models)
    policy = Policy(models / "policy.npz")
    results = []
    for scale in (1.0, 0.5):
        counts = defaultdict(Counter)
        latency = defaultdict(list)
        size = defaultdict(list)
        for group, data, task in rows:
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None or list(frame.shape[1::-1]) != task["img_size"]:
                raise ValueError("Unexpected image dimensions")
            if scale != 1.0:
                frame = cv2.resize(
                    frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )
            outputs = list(
                _rank(baseline, policy, engine, frame, task["instruction"], scale)
            )
            # Only now access the reference area. The public annotation viewer
            # uses [x0, y0, x1, y1]. Follow the same half-open metric as v2.
            rect = task["bbox"]
            x, y, r, b = rect
            if not (
                0 <= x < r <= task["img_size"][0] and 0 <= y < b <= task["img_size"][1]
            ):
                raise ValueError("Malformed reference")
            for method, candidates, ranked, duration in outputs:
                for scope in (group, "combined"):
                    key = (scope, method)
                    latency[key].append(duration)
                    size[key].append(len(candidates))
                    m = counts[key]
                    m["n"] += 1
                    m["covered"] += int(any(inside(rect, p) for p in candidates))
                    for k in (1,) if method == "legacy" else (1, 5, 10):
                        m[f"rank_at_{k}"] += int(
                            any(inside(rect, p) for p in ranked[:k])
                        )
        for key, m in counts.items():
            results.append(
                {
                    "scale": scale,
                    "subset": key[0],
                    "method": key[1],
                    "counts": m,
                    "latency_cpu_ms": stats(latency[key]),
                    "candidates": stats(size[key]),
                }
            )
        print(scale, "completed", flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, default=Path("reports/glyph-pro.json"))
    args = p.parse_args()
    cv2.setNumThreads(1)
    frozen = {
        path.name: _sha(path.read_bytes())
        for path in [
            args.models / "glyphs.onnx",
            *sorted(Path("shira").glob("glyph*.py")),
        ]
    }
    rows = material(args.cache, args.download)
    report = {
        "scope": "Independent transfer after freezing both contour selectors, vocabulary and network. All Windows icon rows in the two public groups. English query only, no OCR or demonstration crop. Half-open x0 y0 x1 y1 in original image coordinates. CPU scan excludes PNG decoding, resizing and ranking. Secondary scale repeats the same tasks.",
        "dataset": REPO,
        "revision": REV,
        "license_on_dataset_card": "MIT",
        "groups": {
            k: {"n": EXPECTED[k], "annotation_sha256": v[1]}
            for k, v in ANNOTATIONS.items()
        },
        "image_bytes": sum(len(data) for _, data, _ in rows),
        "image_digest": _sha(
            b"".join(hashlib.sha256(data).digest() for _, data, _ in rows)
        ),
        "frozen": frozen,
        "metrics": compare(rows, args.models),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
