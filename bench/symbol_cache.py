"""Bounded per-frame feature cache, private and independent of target rectangles."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from bench.glyph_window import _signature, decode, encode
from bench.symbol_set import LIMIT, VERSION
from bench.window_archive_set import image_bytes, key
from shira.glyph_dense import dense_candidates
from shira.window_features import Frame, field_boxes, small_captions
from shira.window_point import WindowPoint


def view(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("unexpected PNG header")
    w = int.from_bytes(data[16:20], "big")
    h = int.from_bytes(data[20:24], "big")
    if min(w, h) < 6 or max(w, h) > 7680 or w * h > 16_800_000:
        raise ValueError("image dimensions")
    x = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if x is None or x.shape != (h, w, 3):
        raise ValueError("image decode")
    s = min(1.0, (2073600 / (w * h)) ** 0.5, 3840 / max(w, h))
    if s < 1:
        x = cv2.resize(x, (int(s * w), int(s * h)), interpolation=cv2.INTER_AREA)
    return x


def signature(models):
    h = hashlib.sha256(_signature(models).encode())
    h.update(VERSION.encode())
    for f in (
        models / "window_read.onnx",
        Path("shira/quick_ocr.py"),
        Path("shira/window_features.py"),
        Path(__file__),
    ):
        h.update(
            hashlib.sha256(
                f.read_bytes().replace(b"\r\n", b"\n")
                if f.suffix == ".py"
                else f.read_bytes()
            ).digest()
        )
    return h.hexdigest()


def capture(net, bgr, sig):
    net.clear()
    t = time.process_time_ns()
    gs = dense_candidates(net.glyphs, bgr, 180)
    t1 = time.process_time_ns()
    words = net.reader(bgr, lambda: False)
    words += small_captions(net.reader.reader, bgr, words)
    fields = field_boxes(bgr)
    t2 = time.process_time_ns()
    return {
        "ocr": words,
        "fields": fields,
        "icons": encode(gs, bgr.shape, sig, round((t1 - t) / 1e6, 3)),
        "ms": round((t2 - t) / 1e6, 3),
    }


def cached_frame(path, sig):
    data = json.loads(path.read_bytes())
    z = data["icons"]
    if z["signature"] != sig:
        raise ValueError("Stale cache")
    return (
        Frame((z["width"], z["height"]), data["ocr"], decode(z), data["fields"]),
        data["ms"],
        z["ms"],
    )


def plans(root, split):
    if split not in LIMIT:
        raise ValueError("split")
    return json.loads((root / (split + ".json")).read_text())


def location(root, split, name):
    return root / split / (key(name) + ".vis")


def cache(root, split, models, offset, stride):
    cv2.setNumThreads(1)
    net = WindowPoint(models, ttl=3)
    sig = signature(models)
    count = 0
    for name, info, _ in plans(root, split)[offset::stride]:
        path = location(root, split, name)
        if not path.is_file():
            bgr = view(image_bytes(root, split, name, info))
            data = capture(net, bgr, sig)
            tmp = path.with_suffix(".part")
            tmp.write_text(
                json.dumps(data, separators=(",", ":"), ensure_ascii=False), "utf-8"
            )
            tmp.replace(path)
        frame, ms, icons = cached_frame(path, sig)
        count += 1
        if count % 20 == 0:
            print(count, frame.count, ms, icons, flush=True)
    print(split, count, flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    arg.add_argument("split", choices=LIMIT)
    arg.add_argument("--models", type=Path, default=Path("models"))
    arg.add_argument("--offset", type=int, default=0)
    arg.add_argument("--stride", type=int, default=1)
    a = arg.parse_args()
    if (
        a.root.resolve().is_relative_to(Path.cwd().resolve())
        or not 0 <= a.offset < a.stride <= 8
    ):
        arg.error("Use a private cache outside the project. Check stride and offset.")
    cache(a.root, a.split, a.models, a.offset, a.stride)
