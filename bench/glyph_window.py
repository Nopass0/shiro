"""Local visual feature cache. No prompts or answer rectangles are used."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from shira.glyph_dense import dense_candidates
from shira.glyphs import Glyph, Glyphs

FORMAT = "glyph-dense-q8-v1"
DIM = 384
LIMIT = 180
EMPTY = np.zeros(DIM, dtype=np.float32)
EMPTY.setflags(write=False)


def _signature(models):
    sources = [
        models / "glyphs.onnx",
        Path("shira/glyphs.py"),
        Path("shira/glyph_contours.py"),
        Path("shira/glyph_vocab.py"),
        Path("shira/glyph_dense.py"),
    ]
    h = hashlib.sha256()
    for path in sources:
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def encode(items, shape, signature, ms):
    """Keep rank features losslessly. Quantize visual directions separately."""
    if len(items) > LIMIT:
        raise ValueError("Too many glyphs")
    entries = [
        {
            "box": g.box,
            "point": g.point,
            "label": g.label,
            "conf": g.conf,
            "labels": g.labels,
            "salience": g.salience,
        }
        for g in items
    ]
    vectors = b""
    if entries:
        x = np.stack([v.descriptor for v in items])
        if x.shape != (len(items), DIM) or not np.isfinite(x).all():
            raise ValueError("Malformed descriptor")
        scale = np.maximum(np.max(np.abs(x), axis=1, keepdims=True), 1.0e-6)
        vectors = np.rint(x * 127.0 / scale).clip(-127, 127).astype(np.int8).tobytes()
    return {
        "format": FORMAT,
        "signature": signature,
        "height": int(shape[0]),
        "width": int(shape[1]),
        "ms": float(ms),
        "items": entries,
        "vectors": base64.b64encode(vectors).decode("ascii"),
    }


def decode(payload, *, visual=True):
    rows = payload["items"]
    if payload["format"] != FORMAT or len(rows) > LIMIT:
        raise ValueError("Unsupported glyph cache")
    if visual:
        raw = base64.b64decode(payload["vectors"], validate=True)
        d = np.frombuffer(raw, dtype=np.int8).reshape(len(rows), DIM).astype(np.float32)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1.0e-6)
        d.setflags(write=False)
    return [
        Glyph(
            tuple(row["box"]),
            tuple(row["point"]),
            row["label"],
            row["conf"],
            tuple((label, score) for label, score in row["labels"]),
            d[i] if visual else EMPTY,
            row["salience"],
        )
        for i, row in enumerate(rows)
    ]


def load(path, *, visual=True):
    """Load items from path_for(CACHE, name, 'glyph').

    visual=False skips decoding embeddings and returns 384 zeros per item.
    The class and text ranking results are identical in both modes.
    """
    return decode(json.loads(Path(path).read_bytes()), visual=visual)


def prepare(parts, models):
    from bench.window_set import CACHE, ROOT, frames, path_for

    cv2.setNumThreads(1)
    engine = Glyphs(models)
    signature = _signature(models)
    (CACHE / "glyph").mkdir(parents=True, exist_ok=True)
    for part in parts:
        costs = []
        n_bytes = 0
        # Frame names only. Deliberately ignore the annotation field.
        for name, _ in frames(part):
            dest = path_for(CACHE, name, "glyph")
            payload = None
            if dest.is_file():
                payload = json.loads(dest.read_bytes())
            if (
                not payload
                or payload.get("signature") != signature
                or payload.get("format") != FORMAT
            ):
                image = cv2.imread(str(ROOT / name), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("Cannot decode a frame")
                start = time.perf_counter_ns()
                items = dense_candidates(engine, image, LIMIT)
                ms = (time.perf_counter_ns() - start) / 1.0e6
                payload = encode(items, image.shape, signature, ms)
                tmp = dest.with_suffix(".glyph-part")
                tmp.write_text(
                    json.dumps(payload, separators=(",", ":"), allow_nan=False),
                    encoding="utf-8",
                )
                tmp.replace(dest)
            # Ensure a complete, readable local record after each atomic write.
            decode(json.loads(dest.read_bytes()))
            costs.append(payload["ms"])
            n_bytes += dest.stat().st_size
            if len(costs) % 80 == 0:
                print(part, len(costs), flush=True)
        print(
            part,
            "frames",
            len(costs),
            "bytes",
            n_bytes,
            "median_ms",
            round(float(np.median(costs)), 2),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument(
        "--parts",
        nargs="+",
        choices=("train", "dev", "test"),
        default=["train", "dev", "test"],
    )
    options = parser.parse_args()
    prepare(options.parts, options.models)
