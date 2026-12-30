"""Factor identical crop and contour work across CPU classifiers.

Per-page records never contain text outside the fixed sign lexicon. Local
caches include public screenshot patches and must stay outside the checkout.
"""

from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from bench.native_symbols_data import items
from bench.stroke_data import samples
from bench.symbol_cache import plans, view
from bench.symbol_lessons import generate
from bench.symbol_set import summary
from bench.window_archive_set import image_bytes
from shira.glyph_dense import _dense_boxes
from shira.glyph_vocab import INDEX, NAMES
from shira.glyphs import (
    Glyphs,
    _color_plane,
    _deduplicate,
    _describe_pixels,
    _glyphs,
    _gray,
    _tile,
)
from shira.symbol import concept, decision, geometry, load_model

FORMAT = 2
MODELS = Path("models")
BOARDS = {"lucide": (3, 36, 7322), "hero": (4, 56, 35506), "ion": (5, 56, 583029)}
SECTIONS = ("train", "dev", "test", "fresh", "native", *BOARDS)
RANK = MODELS / "window_symbol.npz"


def original(path, split):
    rows = (
        json.loads((path / "fresh.json").read_bytes())
        if split == "fresh"
        else plans(path, split)
    )
    print(split, summary(rows), flush=True)
    for name, info, queries in rows:
        pixels = view(image_bytes(path, split, name, info))
        yield pixels, [(INDEX.get(concept(q), 0), [box]) for q, box in queries]


def as_relative(w, h, label, rects):
    return int(label), [
        list(map(float, (x / w, y / h, r / w, b / h))) for x, y, r, b in rects
    ]


def panel_record(path, section):
    family, count, seed = BOARDS[section]
    x, y, _ = samples(path, family)
    gallery = {int(k): x[y == k, -1] for k in np.unique(y)}
    for i in range(count):
        bgr, truth, negatives = generate(gallery, seed + i)
        h, w = bgr.shape[:2]
        qs = [as_relative(w, h, label, rects) for label, rects in truth.items()]
        qs.extend((int(k), []) for k in negatives[:18])
        yield bgr, qs


def windows(path):
    for i in range(30):
        frame = cv2.imread(str(path / f"{i:03d}.png"), cv2.IMREAD_COLOR)
        if frame is None or frame.shape[:2] != (338, 830):
            raise ValueError("Unexpected native window dimensions")
        names, labels, _ = items(i)
        h, w = frame.shape[:2]
        all_boxes = {}
        for j, name in enumerate(names):
            x, y = 31 + j % 10 * 78, 94 + j // 10 * 71
            all_boxes.setdefault(name, []).append((x, y, x + 67, y + 59))
        yield (
            frame,
            [
                as_relative(w, h, INDEX[name], all_boxes.get(name, []))
                for name in labels
            ],
        )


def rolling_hash(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def pixels(path, archive, split, native):
    if split in BOARDS:
        return panel_record(path, split)
    if split == "native":
        return windows(native)
    return original(archive, split)


def pack(path, archive, split, native):
    batches = []
    rectangles = []
    entries = []
    st = time.process_time()
    offset = 0
    for i, (frame, qs) in enumerate(pixels(path, archive, split, native)):
        h, w = frame.shape[:2]
        gray = _gray(frame)
        plane = _color_plane(frame)
        boxes = _dense_boxes(gray, plane)
        tiles = [_tile(gray, plane, b) for b in boxes]
        tag = sha256(np.ascontiguousarray(frame)).hexdigest()
        entries.append((w, h, offset, len(tiles), tag, qs))
        offset += len(tiles)
        batches.extend(tiles)
        rectangles.extend(boxes)
        if (i + 1) % 75 == 0:
            print(i + 1, offset, flush=True)
    if len(batches) > 175_000 or not batches:
        raise ValueError("Empty or oversized job")
    file = path / ("samples-" + split + ".npz")
    np.savez(
        file,
        version=FORMAT,
        records=json.dumps(entries),
        tiles=np.stack(batches),
        boxes=np.asarray(rectangles, np.int32),
    )
    print(
        split,
        len(entries),
        sum(len(e[-1]) for e in entries),
        offset,
        rolling_hash(entries),
        round(time.process_time() - st, 2),
        flush=True,
    )


def prepared(path, section):
    with np.load(path / f"samples-{section}.npz", allow_pickle=False) as f:
        if int(f["version"]) != FORMAT:
            raise ValueError("Old format")
        return json.loads(str(f["records"])), f["tiles"], f["boxes"]


def records(rows, tiles, boxes, model):
    recognizer = Glyphs(model)
    for w, h, start, n, tag, asks in rows:
        items = []
        if n:
            stop = start + n
            p, desc = _describe_pixels(recognizer.net, tiles[start:stop])
            cuts = boxes[start:stop].tolist()
            items = _deduplicate(_glyphs(cuts, (h, w), p, desc), 180)
        geom = geometry(items, (w, h)) if items else None
        for label, bounds in asks:
            hit = np.zeros(len(items), bool)
            if len(bounds) == 1 and items:
                rect = np.asarray(bounds[0]) * [w, h, w, h]
                hit = ((rect[:2] <= geom.pts) & (geom.pts <= rect[2:])).all(axis=1)
            yield tag, label, len(bounds), geom, hit


def evaluate(path, section, model):
    rank = load_model(RANK)
    time0 = time.process_time()
    rows, tiles, boxes = prepared(path, section)
    counts = np.zeros((3, 6), int)
    for _, label, n, s, hit in records(rows, tiles, boxes, model):
        g, _, reason = decision(rank, s, NAMES[label])
        ok = g is not None and hit[s.items.index(g)]
        counts[n] += np.array(
            [
                1,
                hit.any(),
                ok,
                reason is None and ok,
                reason is None and not ok,
                reason == "competing",
            ]
        )
    return {
        "size": len(rows),
        "fingerprint": rolling_hash(rows),
        "counts": counts.tolist(),
        "cpu_seconds": round(time.process_time() - time0, 3),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("sections", nargs="+", choices=SECTIONS)
    p.add_argument("--archive", type=Path)
    p.add_argument("--native", type=Path)
    p.add_argument("--run", nargs="+", default=[])
    a = p.parse_args()
    if a.path.resolve().is_relative_to(Path.cwd().resolve()):
        p.error("Use private scratch outside the project")
    cv2.setNumThreads(1)
    for section in a.sections:
        if not a.run:
            pack(a.path, a.archive, section, a.native)
        for name in a.run:
            directory = MODELS if name == "original" else a.path / name
            item = evaluate(a.path, section, directory)
            print(section, name, item["counts"], item["cpu_seconds"], flush=True)
            dst = a.path / f"score-{section}-{name}.json"
            dst.write_text(json.dumps(item, indent=2) + "\n")


if __name__ == "__main__":
    main()
