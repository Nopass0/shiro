"""WinDeskGround splits by application domain. No filenames or labels in features."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.windesk import ROOT, queries, sha
from shira.detector import Detector
from shira.icons import Icons
from shira.language import Element
from shira.ocr import OCR
from shira.quick_ocr import QuickIndex, QuickReader
from shira.window_features import field_boxes, small_captions

CACHE = Path("data/cache/windesk")
TEST = {"Communication", "File&System_Utilitiess"}
DEV = {"Browsers"}
TRAIN = {
    "Advanced_Tools",
    "Productivity",
    "Gaming",
    "Developer_Tools",
    "Media&Entertainment",
    "Utilities",
}


def split(name):
    group = name.split("/")[0]
    if group in TEST:
        return "test"
    if group in DEV:
        return "dev"
    if group in TRAIN:
        return "train"
    raise ValueError("domain")


def frames(part, root=ROOT):
    src = queries(root, domains={"train": TRAIN, "dev": DEV, "test": TEST}[part])
    names = sorted(path for path in src if split(path) == part)
    for name in names:
        yield name, src[name]


def records(kind="fast", model=Path("models"), base=Path(".local/models")):
    if kind == "fast":
        from bench.quick_ocr import dynamic

        ocr = QuickIndex(
            QuickReader(dynamic(model / "glyph_check.onnx"), margin=12),
            limit=350,
            split=True,
        )
    else:
        ocr = OCR(base, 1)
    icons = Icons(model / "icons.onnx", 1)
    detector = Detector(model / "detector.onnx", 1)

    def encode(img):
        h, w = img.shape[:2]
        start = time.perf_counter()
        if kind == "fast":
            ocr.clear()
            labels = [
                (Element(t, "text", (x, y, r, b), source="ocr"), p)
                for x, y, r, b, t, p in ocr(img)
            ]
        else:
            labels = [(n, 1.0) for n in ocr(img, 1280)]
        t1 = time.perf_counter()
        glyphs = icons(img, threshold=0.28)
        t2 = time.perf_counter()
        shapes = detector(img, threshold=0.22)
        t3 = time.perf_counter()
        return {
            "size": [w, h],
            "kind": kind,
            "ms": np.round(np.diff([start, t1, t2, t3]) * 1000, 3).tolist(),
            "nodes": [
                [
                    n.label,
                    n.source,
                    n.role,
                    [round(float(x), 7) for x in n.box],
                    round(float(p), 6),
                ]
                for n, p in labels + glyphs + shapes
            ],
        }

    return encode


def path_for(cache, name, kind):
    return cache / kind / (sha(name.encode()) + ".json")


def additions(name, labels, reader, root=ROOT, cache=Path("/dev/shm/windesk")):
    path = path_for(cache, name, "small-v1")
    if path.is_file():
        return json.loads(path.read_text("utf8"))
    image = cv2.imread(str(root / name), 1)
    if image is None:
        raise ValueError("No local frame")
    items = small_captions(reader, image, labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(items), encoding="utf8")
    tmp.replace(path)
    return items


def controls(name, root=ROOT, cache=Path("/dev/shm/windesk")):
    path = path_for(cache, name, "fields-v1")
    if path.is_file():
        return json.loads(path.read_text("utf8"))
    cv2.setNumThreads(1)
    image = cv2.imread(str(root / name), 1)
    if image is None:
        raise ValueError("No local frame")
    items = field_boxes(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(items), encoding="utf8")
    tmp.replace(path)
    return items


def prepare(parts, kind, root=ROOT, cache=CACHE):
    cv2.setNumThreads(1)
    (cache / kind).mkdir(parents=True, exist_ok=True)
    encode = records(kind)
    for part in parts:
        count = 0
        costs = []
        for i, (name, qs) in enumerate(frames(part, root)):
            dest = path_for(cache, name, kind)
            if not dest.is_file():
                image = cv2.imread(str(root / name), 1)
                if image is None:
                    raise ValueError(name)
                data = encode(image)
                tmp = dest.with_suffix(".part")
                tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                tmp.replace(dest)
            else:
                data = json.loads(dest.read_text("utf-8"))
            costs.append(data["ms"])
            count += len(qs)
            if i % 40 == 39:
                print(part, i + 1, count, np.median(costs, axis=0), flush=True)
        print(part, len(costs), count, np.median(costs, axis=0), flush=True)


def read(part, kind="fast", cache=CACHE, root=ROOT):
    for name, qs in frames(part, root):
        data = json.loads(path_for(cache, name, kind).read_text("utf8"))
        yield name, qs, data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--parts", nargs="+", choices=["train", "dev", "test"], default=["train", "dev"]
    )
    p.add_argument("--kind", choices=["fast", "pp"], default="fast")
    p.add_argument(
        "--export", type=Path, help="Export the variable-width OCR model only"
    )
    args = p.parse_args()
    if args.export:
        from bench.quick_ocr import dynamic

        args.export.write_bytes(dynamic(Path("models/glyph_check.onnx")))
    else:
        prepare(args.parts, args.kind)
