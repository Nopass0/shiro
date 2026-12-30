"""Rank hard lookalikes independently from the unique goal.

The untouched external test uses Bootstrap Icons. Labels of both copies are
visible only to this benchmark's evaluator, never to its Rust solver.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import tarfile
from collections import Counter, defaultdict

import cv2
import numpy as np

from scripts.get_vision import RAW, download

from .exemplar_cases import Case, Extract, inside, paint, palette
from .exemplar_set import OUT, load

PIN = "c68c68dc483cc06c897873d2452e23d33f21865d205edc51349332313bdfdae5"
MODES = (
    "single",
    "zoom",
    "twin",
    "contrast",
    "blank",
    "triple",
    "inverse",
    "single",
    "theme",
    "degrade",
)
COUNTS = {"train": 4800, "dev": 1200, "bootstrap": 3200, "reserve": 1300}
SEEDS = {"train": 83192, "dev": 54137, "bootstrap": 1138220, "reserve": 29315}


def bootstrap():
    import cairosvg

    path = RAW / "bootstrap-icons-1.11.3.tgz"
    download("https://registry.npmjs.org/bootstrap-icons/-/" + path.name, path, PIN)
    images = []
    seen = set()
    # Remove literal raster duplicates, including any from the training library.
    with np.load(OUT / "fluent.npz") as a:
        for raster in a["glyph"].reshape(-1, 60, 60):
            seen.add(hashlib.sha256(raster.tobytes()).digest())
    with tarfile.open(fileobj=io.BytesIO(path.read_bytes())) as files:
        for m in sorted(files, key=lambda m: m.name):
            if not m.isfile() or not re.fullmatch(
                r"package/icons/[a-z0-9-]+\.svg", m.name
            ):
                continue
            data = files.extractfile(m).read()
            if b"href=" in data or b"<!ENTITY" in data:
                continue
            raw = cairosvg.svg2png(bytestring=data, output_width=60, output_height=60)
            rgba = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
            if rgba.shape != (60, 60, 4):
                continue
            mask = rgba[:, :, 3].copy()
            digest = hashlib.sha256(mask.tobytes()).digest()
            if mask.std() < 25 or digest in seen:
                continue
            seen.add(digest)
            images.append(mask)
    bank = np.stack(images)
    small = np.stack(
        [cv2.resize(item, (12, 12), interpolation=cv2.INTER_AREA) for item in bank]
    )
    z = small.reshape(len(bank), -1).astype(np.float32)
    z -= z.mean(1, keepdims=True)
    z /= np.maximum(1, np.linalg.norm(z, axis=1, keepdims=True))
    sim = z @ z.T
    np.fill_diagonal(sim, -np.inf)
    near = np.argsort(-sim, kind="stable")[:, :32]
    return bank, near


def cases(part, n=None):
    if part == "bootstrap":
        bank, near = bootstrap()
    else:
        a, near = load(part)
        bank = a[:, 0]
    n = n or COUNTS[part]
    rng = np.random.default_rng(SEEDS[part])
    cols, rows = 10, 6
    count = cols * rows
    for i in range(n):
        if i % len(bank) == 0:
            plan = rng.permutation(len(bank))
        key = int(plan[i % len(bank)])
        mode = MODES[i % len(MODES)]
        src = int(rng.choice([16, 18, 20, 22, 24, 28, 30, 32, 36]))
        border = int(rng.integers(2, 6))
        bg, fg = palette(rng)
        ref = np.empty((src + 2 * border, src + 2 * border, 3), np.uint8)
        ref[:] = bg
        ref[border:-border, border:-border] = paint(bank[key], src, bg, fg)
        cell = 52
        ids = rng.choice(len(bank), count, replace=len(bank) < count)
        ids[ids == key] = (key + 7) % len(bank)
        ids[: len(near[key])] = near[key]
        rng.shuffle(ids)
        slots = rng.permutation(count)
        if mode == "blank":
            wanted = []
        elif mode in ("single", "theme", "degrade"):
            wanted = list(slots[:1])
        else:
            wanted = list(slots[: 3 if mode == "triple" else 2])
        for slot in wanted:
            ids[slot] = key
        rgb = np.empty((cell * rows, cell * cols, 3), np.uint8)
        rgb[:] = bg
        goal = []
        for j, g in enumerate(ids):
            x0, y0 = j % cols * cell, j // cols * cell
            side = int(
                np.clip(
                    round(src * rng.choice([0.78, 0.9, 1.0, 1.0, 1.1, 1.25])), 14, 40
                )
            )
            local, ink = bg, fg
            if rng.uniform() < 0.22:
                _, ink = palette(rng, dark=bool(bg.mean() < 128))
            if j in wanted:
                order = wanted.index(j)
                if order == 0 and mode not in ("theme", "degrade") or mode == "twin":
                    side = src
                    ink = fg
                elif mode == "contrast":
                    side = max(14, int(0.90 * src))
                    ink = np.clip(fg + 28, 0, 255)
                elif mode == "inverse":
                    local, ink = palette(rng, dark=bool(bg.mean() >= 128))
                elif mode == "theme":
                    _, ink = palette(rng, dark=bool(bg.mean() < 128))
                    side = src
                else:
                    _, ink = palette(rng, dark=bool(bg.mean() < 128))
                    side = int(
                        np.clip(
                            round(src * rng.choice([0.68, 0.80, 1.22, 1.48])), 14, 40
                        )
                    )
            x = x0 + (cell - side) // 2 + int(rng.integers(-1, 2))
            y = y0 + (cell - side) // 2 + int(rng.integers(-1, 2))
            rgb[y0 + 1 : y0 + cell - 1, x0 + 1 : x0 + cell - 1] = local
            rgb[y : y + side, x : x + side] = paint(bank[g], side, local, ink)
            if j in wanted:
                goal.append((wanted.index(j), (x, y, x + side, y + side)))
        if mode == "degrade":
            rgb = cv2.GaussianBlur(rgb, (3, 3), 0.62)
        targets = [b for _, b in sorted(goal)]
        yield (
            Case(
                ref, rgb, targets[0] if targets else None, mode, key, len(targets) > 1
            ),
            targets,
        )


def extract(part, wide=False):
    cv2.setNumThreads(1)
    ex = Extract(OUT / "libfoil.so") if wide else Extract()
    if wide:
        ex.feat = np.empty((8192, 52), np.float32)
    tag = "wide" if wide else "twins"
    stats = defaultdict(list)
    outcomes = Counter()
    for i, (case, targets) in enumerate(cases(part)):
        n, b, x, eq, cost = ex(case)
        label = np.zeros(len(b), np.int8)
        for j, t in enumerate(targets):
            label[inside(b, t)] = j + 1
        exact = bool(0 < eq[2] < 99999)
        stats["status"].append(n)
        stats["box"].append(b)
        stats["features"].append(x)
        stats["label"].append(label)
        stats["goal"].append(label == 1)
        stats["target"].append(case.target or (0, 0, 0, 0))
        stats["single"].append(eq)
        stats["single_ok"].append(inside(eq[None], case.target)[0])
        stats["valid"].append(len(targets) == 1)
        stats["ambiguous"].append(case.ambiguous)
        stats["mode"].append(case.mode)
        stats["group"].append(case.group)
        stats["cost"].append(cost)
        outcomes[case.mode, exact, bool((label > 1).any()), n < 0] += 1
        if (i + 1) % 600 == 0:
            print(part, i + 1, flush=True)
    batch = {
        k: (
            np.concatenate(v)
            if k in ("features", "label", "goal", "box")
            else np.array(v)
        )
        for k, v in stats.items()
    }
    batch["ix"] = np.repeat(
        np.arange(len(batch["status"])), np.maximum(batch["status"], 0)
    )
    np.savez_compressed(OUT / f"{tag}-{part}.npz", **batch)
    print(dict(outcomes), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=COUNTS)
    cli.add_argument("--wide", action="store_true")
    args = cli.parse_args()
    extract(args.part, args.wide)
