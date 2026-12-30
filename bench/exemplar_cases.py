"""Reproducible synthetic and recorded desktop tests of the Rust matcher."""

from __future__ import annotations

import argparse
import ctypes as c
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256

import cv2
import numpy as np

from scripts.windesk import ROOT

from .exemplar_set import OUT, PARTS, load
from .window_set import frames


@dataclass
class Case:
    ref: np.ndarray
    image: np.ndarray
    target: tuple[int, ...] | None
    mode: str
    group: int
    ambiguous: bool = False


class Extract:
    def __init__(self, path=OUT / "libcase.so"):
        self.f = c.CDLL(str(path.resolve())).sample
        self.f.restype = c.c_int
        self.f.argtypes = [c.c_void_p, c.c_uint32, c.c_uint32] * 2 + [c.c_void_p] * 4
        self.single = np.empty(4, np.uint32)
        self.box = np.empty((8192, 4), np.uint32)
        self.feat = np.empty((8192, 36), np.float32)
        self.cost = np.empty(2, np.float64)

    def __call__(self, item):
        args = []
        for x in [item.ref, item.image]:
            assert (
                x.flags.c_contiguous
                and x.dtype == np.uint8
                and x.ndim == 3
                and x.shape[-1] == 3
            )
            args += [x.ctypes.data, x.shape[1], x.shape[0]]
        self.single.fill(0)
        self.cost.fill(0)
        n = self.f(
            *args,
            *(a.ctypes.data for a in (self.single, self.box, self.feat, self.cost)),
        )
        boxes = self.box[: max(n, 0)].copy()
        feats = self.feat[: max(n, 0)].copy()
        return n, boxes, feats, self.single.copy(), self.cost.copy()


def palette(rng, dark=None):
    dark = rng.integers(2) if dark is None else dark
    bg = int(rng.integers(22, 65) if dark else rng.integers(213, 256))
    fg = int(rng.integers(179, 256) if dark else rng.integers(0, 100))
    base = np.clip(bg + rng.integers(-7, 8, size=3), 0, 255)
    accent = np.clip(fg + rng.integers(-22, 23, size=3), 0, 255)
    if rng.random() < 0.40:
        accent[rng.integers(3)] = rng.integers(17, 230)
    return base, accent


def paint(mask, side, bg, fg):
    alpha = cv2.resize(mask, (side, side), interpolation=cv2.INTER_AREA).astype("f")[
        :, :, None
    ]
    return np.uint8(np.rint(bg + (fg - bg) * (alpha / 255.0)))


def synthetic(part, n, seed, size=(728, 405), marked=False):
    bank, near = load(part)
    rng = np.random.default_rng(seed)
    width, height = size
    plan = rng.permutation(len(bank))
    for i in range(n):
        k = plan[i % len(bank)]
        kind = (
            "scale",
            "palette",
            "redraw",
            "codec",
            "shadow",
            "weight",
            "absent",
            "conflict",
            "twins",
            "identical",
            "missing",
            "scale",
        )[i % 12]
        if marked:
            kind = ("identical", "twins", "scale", "redraw", "absent", "conflict")[
                i % 6
            ]
        src = int(rng.choice([16, 20, 24, 28, 32, 36]))
        pad = int(rng.integers(2, 6))
        sbg, sfg = palette(rng)
        pattern = paint(bank[k, 0], src, sbg, sfg)
        ref = np.empty((src + pad * 2, src + pad * 2, 3), np.uint8)
        ref[:] = sbg
        ref[pad:-pad, pad:-pad] = pattern
        bg, fg = palette(rng)
        dst = int(rng.choice([16, 20, 24, 28, 32, 36, 40]))
        if kind in ("palette", "identical", "twins", "conflict", "codec"):
            dst = src
        if kind == "scale":
            dst = max(14, int(src * rng.choice([0.69, 0.82, 1.25, 1.6])))
        if kind in ("identical", "twins", "conflict"):
            bg, fg = sbg, sfg
        grid = int(max(dst + 2 * pad + 6, rng.integers(46, 68)))
        nx, ny = (width - 10) // grid, (height - 10) // grid
        count = nx * ny
        ix = rng.permutation(count)
        ids = rng.choice(len(bank), size=count, replace=count > len(bank))
        ids[ids == k] = (k + 1) % len(bank)
        rank = min(count, len(near[k]))
        ids[:rank] = near[k, :rank]
        ids = ids[ix]
        where, other = rng.choice(count, 2, replace=False)
        missing = kind in ("missing", "absent")
        if not missing:
            ids[where] = k
        if kind in ("conflict", "twins"):
            ids[other] = k
        img = np.empty((height, width, 3), np.uint8)
        img[:] = bg
        box = None
        for slot, id_ in enumerate(ids):
            jx, jy = rng.integers(-2, 3, size=2)
            center = (
                5 + (slot % nx) * grid + grid // 2 + jx,
                5 + (slot // nx) * grid + grid // 2 + jy,
            )
            side = dst
            weight = 0
            if kind == "weight" or (kind == "missing" and slot % 3 == 1):
                weight = 1
            if kind == "redraw":
                weight = 2
            color = fg
            if kind == "conflict" and slot == other:
                color = np.clip(np.asarray(color) + 28, 0, 255)
                side = max(14, int(dst * 0.90))
            x, y = center[0] - side // 2, center[1] - side // 2
            patch = paint(bank[id_, weight], side, bg, color)
            img[y : y + side, x : x + side] = patch
            if slot == where:
                box = (x, y, x + side, y + side)
        if kind == "codec":
            ok, z = cv2.imencode(
                ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(67, 92))]
            )
            assert ok
            img = cv2.imdecode(z, cv2.IMREAD_COLOR)
        if kind == "shadow":
            img = cv2.GaussianBlur(img, (3, 3), 0.68)
        if missing:
            box = None
        yield Case(ref, img, box, "grid." + kind, int(k), kind in ("conflict", "twins"))


def real_pairs(part):
    """Same literal instruction across different frames. Do not inspect visual similarity."""
    groups = defaultdict(list)
    for filename, labels in frames(part):
        for q, b in labels:
            groups[(filename.split("/")[0], q.casefold().strip())].append((filename, b))

    def open_box(filename, b):
        im = cv2.imread(str(ROOT / filename))
        h, w = im.shape[:2]
        rect = tuple(round(x * y) for x, y in zip(b, (w, h, w, h)))
        return im, rect

    for group, (_, rows) in enumerate(sorted(groups.items())):
        if len(rows) < 2:
            continue
        seen = Counter(k for k, _ in rows)
        rows = [row for row in rows if seen[row[0]] == 1]
        if len(rows) < 2:
            continue
        for i in range(len(rows)):
            src, (l, t, r, b) = open_box(*rows[i])
            if min(r - l, b - t) < 12 or max(r - l, b - t) > 144:
                continue
            image, box = open_box(*rows[(i + 1) % len(rows)])
            h, w = image.shape[:2]
            if max(h, w) > 3840 or w * h > 2_073_600:
                continue
            if sha256(src).digest() == sha256(image).digest():
                continue
            yield Case(src[t:b, l:r].copy(), image, box, "pair.real", group)


def rendered(part, limit, seed):
    """Use a different real frame as clutter. Marked variants are simulated."""
    rows = list(frames(part))
    rng = np.random.default_rng(seed)
    grid = rng.permutation(len(rows))
    count = 0
    for source_id in grid:
        name, labels = rows[source_id]
        src = cv2.imread(str(ROOT / name))
        for _, b0 in labels:
            h, w = src.shape[:2]
            l, t, r, b = [round(x * y) for x, y in zip(b0, (w, h, w, h))]
            if min(r - l, b - t) < 12 or max(r - l, b - t) > 140:
                continue
            ref = src[t:b, l:r].copy()
            other = int(rng.integers(len(rows)))
            if other == source_id:
                other = (other + 1) % len(rows)
            image = cv2.imread(str(ROOT / rows[other][0]))
            if image.shape[0] * image.shape[1] > 2_073_600:
                image = cv2.resize(
                    image, None, fx=0.65, fy=0.65, interpolation=cv2.INTER_AREA
                )
            if (
                max(image.shape[:2]) > 3840
                or image.shape[0] * image.shape[1] > 2_073_600
            ):
                continue
            if image.shape == src.shape and np.array_equal(image, src):
                continue
            kinds = ("moved", "moved", "scaled", "encoded", "duplicated")
            mode = kinds[count % len(kinds)]
            trial = ref
            if mode == "scaled":
                scale = rng.choice((0.8, 1.20, 1.5))
                trial = cv2.resize(
                    ref, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR
                )
            ih, iw = trial.shape[:2]
            h, w = image.shape[:2]
            if iw * 2 + 6 >= w or ih + 6 >= h:
                continue
            x = int(
                rng.integers(3, (w - iw - 2 if mode != "duplicated" else w // 2 - iw))
            )
            y = int(rng.integers(3, h - ih - 2))
            image[y : y + ih, x : x + iw] = trial
            if mode == "duplicated":
                image[y : y + ih, x + w // 2 : x + w // 2 + iw] = trial
            if mode == "encoded":
                ok, z = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
                assert ok
                image = cv2.imdecode(z, cv2.IMREAD_COLOR)
            yield Case(
                ref,
                image,
                (x, y, x + iw, y + ih),
                "desktop." + mode,
                int(source_id),
                mode == "duplicated",
            )
            count += 1
            if count == limit:
                return


def examples(source, part, count):
    seed = 412909 + 311 * PARTS.index(part)
    return {
        "grid": lambda: synthetic(part, count, seed),
        "desktop": lambda: rendered(part, count, seed),
        "pair": lambda: real_pairs(part),
    }[source]()


def inside(areas, target):
    if target is None:
        return np.zeros(len(areas), bool)
    x, y = ((areas[:, 0] + areas[:, 2]) * 0.5, (areas[:, 1] + areas[:, 3]) * 0.5)
    l, t, r, b = target
    return (x >= l) & (x < r) & (y >= t) & (y < b)


def run(args):
    cv2.setNumThreads(1)
    reader = Extract()
    rec = defaultdict(list)
    for i, f in enumerate(examples(args.source, args.part, args.count)):
        n, b, x, eq, cost = reader(f)
        valid = f.target is not None and not f.ambiguous
        row = {
            "status": n,
            "box": b,
            "features": x,
            "goal": inside(b, f.target),
            "single": eq,
            "single_ok": inside(eq[None], f.target)[0],
            "target": f.target or (0, 0, 0, 0),
            "group": f.group,
            "valid": valid,
            "ambiguous": f.ambiguous,
            "mode": f.mode,
            "cost": cost,
            "size": f.image.shape[:2][::-1],
        }
        for k, v in row.items():
            rec[k].append(v)
        if (i + 1) % 500 == 0:
            print(i + 1, round(float(np.median(rec["cost"], 0).sum()), 3), flush=True)
    assert rec["status"]
    batch = {
        k: (np.concatenate(seq) if k in ("features", "box", "goal") else np.array(seq))
        for k, seq in rec.items()
    }
    batch["ix"] = np.repeat(
        np.arange(len(batch["status"])), np.maximum(batch["status"], 0)
    )
    name = f"{args.source}-{args.part}.npz"
    np.savez_compressed(OUT / name, **batch)
    print(
        name,
        len(batch["status"]),
        batch["features"].shape,
        int((batch["status"] < 0).sum()),
        np.median(batch["cost"], 0),
        np.percentile(batch["cost"], 95, axis=0),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", choices=("grid", "pair", "desktop"))
    p.add_argument("part", choices=PARTS)
    p.add_argument("--count", default=640, type=int)
    run(p.parse_args())
