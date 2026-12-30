"""Synthetic curriculum. Independent painters for eight families, no ARC data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from shira.arc_route import NAMES, describe

OUT = Path("runs/arc/route")


def _sample(rng, folder, k, style):
    side = (8, 15) if folder == 0 else (10, 21) if folder == 1 else (17, 29)
    h, w = map(int, rng.integers(*side, 2))
    a = np.zeros((h, w), np.uint8)
    b = a.copy()

    if k == 0:
        # Aligned rectangles. The only inserted marks lie inside shared rows.
        for start in range(0, h - 3, 6):
            y = start + rng.integers(1, 3)
            v = min(y + int(rng.integers(1, 4)), h)
            x = int(rng.integers(1, w // 2))
            t = int(rng.integers(w // 2 + 1, w - 1))
            a[y:v, max(x - 1, 0) : x + 1] = 1
            a[y:v, t : t + 2] = 1
            b[y:v, x + 1 : t] = 2
        b[a > 0] = 1
    elif k == 1:
        if style % 2:
            # Towers anchored at a border, with barriers.
            for x in rng.choice(
                w, size=int(rng.integers(1, max(2, w // 3))), replace=False
            ):
                a[0, x] = 1
                stop = rng.integers(3, h + 1)
                b[:stop, x] = 1
                if stop < h:
                    a[stop, x] = b[stop, x] = 2
        else:
            # A contiguous snake path that can exit midway through a turn.
            x = int(rng.integers(0, w // 2))
            a[0, x] = 1
            bottom = True
            step = 2 + style // 2
            while x < w:
                b[:, x] = 1
                b[-1 if bottom else 0, x + 1 : x + step] = 2
                x += step
                bottom = not bottom
    elif k == 2:
        y = int(rng.integers(2, h - 2))
        a[y, :] = b[y, :] = 1
        for x in rng.choice(w, size=int(rng.integers(2, max(3, w - 2))), replace=False):
            d = int(rng.integers(0, h - 1))
            py = d + int(d >= y)
            a[py, x] = 2
            b[y + int(np.sign(py - y)), x] = 2 if style % 2 else 1
    elif k == 3:
        # Mirror a nonsymmetric seed through the horizontal midline.
        count = int(rng.integers(3, max(4, w)))
        row = rng.integers(0, h // 2, size=count)
        col = rng.integers(0, w, size=count)
        a[row, col] = rng.integers(1, 4, size=count)
        b[:] = a
        b[h - 1 - row, col] = a[row, col] if style % 2 else 4
    elif k == 4:
        # Recover missing corners around pairs of diagonally touching blocks.
        n = max(1, min(h, w) // (4 if style % 2 else 6))
        y = int(rng.integers(0, h - 4 * n + 1))
        x = int(rng.integers(0, w - 4 * n + 1))
        for off in (1, 2):
            a[y + off * n : y + (off + 1) * n, x + off * n : x + (off + 1) * n] = 1
        b[:] = a
        b[y : y + n, x + 3 * n : x + 4 * n] = 2
        b[y + 3 * n : y + 4 * n, x : x + n] = 2
    elif k == 5:
        # A rectangular colored ring with a hollow center.
        y, x = int(rng.integers(1, h // 3)), int(rng.integers(1, w // 3))
        v, u = int(rng.integers(y + 3, h)), int(rng.integers(x + 3, w))
        a[y:v, [x, u - 1]] = 1
        a[[y, v - 1], x:u] = 1
        b[:] = a
        if style % 2:
            for j, (r, c) in enumerate(((y + 1, x + 1), (v - 2, u - 2))):
                if v - y < 4 or u - x < 4:
                    continue
                a[r, c] = j + 2
                b[(v if j == 0 else y - 1), (u if j == 0 else x - 1)] = j + 2
            if np.array_equal(a, b):
                b[y + 1 : v - 1, x + 1 : u - 1] = 2
        else:
            b[y + 1 : v - 1, x + 1 : u - 1] = 2
    elif k == 6:
        # Three-pixel extension in the direction marked by a side point.
        y = int(rng.integers(2, h - 3))
        v = int(rng.integers(y + 3, h + 1))
        x = int(rng.integers(0, w // 2))
        u = int(rng.integers(x + 3, w + 1))
        c = int(rng.integers(x + 1, u - 1))
        a[y:v, x:u] = 1
        a[y, c] = 2
        b[:] = a
        b[:y, c - 1 : c + 2] = 1
        b[:y, c] = 2
    elif k == 7:
        # Unknown band phase and period.
        n = int(rng.integers(2, min(h // 2, 6)))
        y = int(rng.integers(0, h - n + 1))
        block = rng.integers(0, 3, size=(n, w), dtype=np.uint8)
        block[:, w // 2] = 1
        a[y : y + n] = block
        for i in range(h):
            off = (i - y) % (n + style % 3)
            if off < n:
                b[i] = block[off]
    return a, b


def make(folder, k, n):
    rng = np.random.default_rng([634720, folder, k, n])
    # One orientation and one palette interpretation per problem.
    turns = int(rng.integers(0, 4))
    style = int(rng.integers(0, 4))
    perm = np.arange(10, dtype=np.uint8)
    rng.shuffle(perm[1:])
    if folder == 2:
        while perm[0] == 0:
            rng.shuffle(perm)

    def pair():
        x, y = _sample(rng, folder, k, style)
        return np.ascontiguousarray(np.rot90(perm[x], turns)), np.ascontiguousarray(
            np.rot90(perm[y], turns)
        )

    examples = [pair() for _ in range(int(rng.integers(2, 5)))]
    return examples, pair()


def compose(out, parts=(0, 1)):
    out.mkdir(exist_ok=True, parents=True)
    for part in parts:
        count, name = ((650, "train"), (125, "val"), (100, "test"))[part]
        x = []
        labels = []
        for k, tag in enumerate(NAMES):
            for i in range(count):
                examples, _ = make(part, k, i)
                features = describe(examples)
                if not np.isfinite(features).all():
                    raise ValueError(tag)
                x.append(features)
                labels.append(k)
        x = np.stack(x)
        y = np.array(labels, dtype="i4")
        meta = {
            "digest": hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest(),
            "count": len(y),
        }
        np.savez(out / (name + ".npz"), x=x, y=y, meta=json.dumps(meta))
        print(name, meta, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    compose(args.out, (2,) if args.test else (0, 1))
