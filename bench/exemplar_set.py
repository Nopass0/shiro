"""Single-example relocation. No window handles, filenames or labels reach search."""

from __future__ import annotations

import argparse
import io
import re
import tarfile
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

OUT = Path("runs/tracepoint")
PARTS = ("train", "dev", "test", "reserve")
SPLITS = (64, 81, 93, 100)
FLUENT = "480f00b88a01e901091be5fe3dfa2aeece46d3ad31da68414327a7e6161b0183"


def fold(name):
    # Keep all sizes/weights of a family together.
    token = int(sha256(name.encode()).hexdigest()[:8], 16) % 100
    return next(part for upper, part in zip(SPLITS, PARTS) if token < upper)


def fluent(folder):
    import cairosvg

    raw = Path("data/raw/fluent.tgz").read_bytes()
    if sha256(raw).hexdigest() != FLUENT:
        raise ValueError("run scripts.get_vision.fluent for 1.1.348")
    names, masks = [], []
    d = defaultdict(dict)
    with tarfile.open(fileobj=io.BytesIO(raw)) as f:
        for item in f:
            m = re.fullmatch(
                r"package/icons/([a-z0-9_]+)_([0-9]+)_(regular|filled)\.svg", item.name
            )
            if m and item.isfile() and int(m[2]) in (16, 20, 24, 28, 32):
                d[m[1]][int(m[2]), m[3]] = f.extractfile(item).read()
    used = set()
    for key, files in sorted(d.items()):
        if (20, "regular") not in files or (20, "filled") not in files:
            continue
        row = []
        for choice in ((20, "regular"), (20, "filled"), (24, "regular")):
            data = files.get(choice, files[20, "regular"])
            png = cairosvg.svg2png(bytestring=data, output_width=60, output_height=60)
            im = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
            if im.ndim != 3 or im.shape[2] != 4:
                break
            row.append(im[:, :, 3])
        if len(row) != 3 or row[0].std() < 25:
            continue
        fingerprint = sha256(row[0].tobytes()).digest()
        if fingerprint in used:
            continue
        used.add(fingerprint)
        names.append(key)
        masks.append(row)
    folder.mkdir(parents=True, exist_ok=True)
    x = np.asarray(masks)
    a = np.array([fold(k) for k in names])
    print(x.shape, {k: int((a == k).sum()) for k in PARTS}, flush=True)
    np.savez_compressed(folder / "fluent.npz", glyph=x, key=names, part=a)


def load(part, folder=OUT):
    with np.load(folder / "fluent.npz") as a:
        glyph = a["glyph"][a["part"] == part]
    # Hard negatives are chosen by shape within this split.
    coarse = np.array(
        [cv2.resize(x[0], (12, 12), interpolation=cv2.INTER_AREA) for x in glyph],
        dtype=np.float32,
    ).reshape(len(glyph), -1)
    coarse -= coarse.mean(1, keepdims=True)
    coarse /= np.maximum(np.linalg.norm(coarse, axis=1, keepdims=True), 1)
    k = min(32, len(coarse) - 1)
    scores = coarse @ coarse.T
    np.fill_diagonal(scores, -np.inf)
    near = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    index = np.argsort(-np.take_along_axis(scores, near, 1), axis=1)
    return glyph, np.take_along_axis(near, index, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    fluent(args.out)
