"""Mix labelled Windows examples with hard negatives in generated toolbars.

Only the training split of the Fluent rendering library is eligible.
The held Bootstrap and Tabler panels have different labels and layouts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from bench.glyph_scenes import PALETTES, draw
from bench.symbol_fit import FIT_SEED, Rows, fit, measures, votes
from shira.glyph_dense import dense_candidates
from shira.glyph_vocab import NAMES
from shira.glyphs import Glyphs
from shira.symbol import K, embeddings, geometry, normalized_bank, picture

SEED = 728164
PANELS = 108


def lessons(folder):
    with np.load(folder / "trial" / "fluent.npz", allow_pickle=False) as data:
        labels = data["labels"]
        tiles = data["tiles"]
    return {int(k): tiles[labels == k] for k in sorted(set(labels)) if k > 0}


def generate(art, n):
    rng = np.random.default_rng(SEED + n)
    palette = tuple(PALETTES)[rng.integers(len(PALETTES))]
    cols, rows = int(rng.integers(6, 15)), int(rng.integers(3, 6))
    step = int(rng.integers(47, 74))
    canvas = np.full(
        ((step + 8) * rows + 48, step * cols + 88, 3), PALETTES[palette][0], np.uint8
    )
    count = rows * cols
    ids = list(map(int, rng.permutation(list(art))))
    twins = int(rng.integers(2, 6)) if n % 4 else 0
    singles = count - 2 * twins
    kept = ids[: singles + twins]
    shown = kept + kept[singles:]
    rng.shuffle(shown)
    # Half of the repeated targets use precisely the same icon rendering.
    pick = {k: rng.integers(len(art[k])) for k in kept}
    samples = {k: [] for k in kept}
    sizes = rng.integers(13, min(32, step // 2) + 1, size=rows)
    for i, k in enumerate(shown):
        r = i // cols
        size = int(sizes[r])
        center = (
            43 + step * (i % cols) + int(rng.integers(-3, 4)),
            42 + r * (step + 8) + int(rng.integers(-3, 4)),
        )
        im = art[k][pick[k] if n % 2 else rng.integers(len(art[k]))]
        box = draw(canvas, center, im, size, palette)
        samples[k].append(box)
    if n % 5 == 1:
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0.58)
    return canvas, samples, ids[len(kept) :]


def extract(folder):
    cv2.setNumThreads(1)
    art = lessons(folder)
    detector = Glyphs(Path("models"))
    bank = normalized_bank(np.load(folder / "trial" / "bank.npy", allow_pickle=False))
    x = {"trial": [], "appearance": []}
    for n in range(PANELS):
        canvas, targets, others = generate(art, n)
        items = dense_candidates(detector, canvas, 180)
        s = geometry(items, canvas.shape[1::-1])
        # Select hard negative labels that the current encoder favors most.
        others = sorted(others, key=lambda i: -s.scores[:, i].max())[:12]
        for label in [*targets, *others]:
            bounds = targets.get(label, [])
            for kind, out in x.items():
                vals, ix = (
                    picture(s, NAMES[label], bank)
                    if kind == "appearance"
                    else embeddings(s, NAMES[label])
                )
                pts = s.pts[ix]
                ok = np.zeros(len(ix), bool)
                if len(bounds) == 1:
                    a, b, c, d = bounds[0]
                    px, py = pts.T
                    ok = (a <= px) & (px < c) & (b <= py) & (py < d)
                pad = K - len(ix)
                out.append(
                    (
                        n,
                        label,
                        len(bounds),
                        len(ix),
                        np.pad(vals, ((0, pad), (0, 0))),
                        np.pad(ok, (0, pad)),
                        np.pad(pts, ((0, pad), (0, 0))),
                    )
                )
        if n % 12 == 11:
            print(n + 1, len(x["trial"]), flush=True)
    for k, t in x.items():
        fields = ["panel", "label", "unique", "count", "x", "y", "points"]
        payload = {
            name: np.stack(v)
            for name, v in zip(fields, zip(*t, strict=True), strict=True)
        }
        np.savez(folder / k / "lessons.npz", **payload)


def augment(rows, path, mode):
    with np.load(path, allow_pickle=False) as f:
        idx = np.arange(len(f["label"]))
        if mode == "small":
            idx = idx[(f["panel"] < 34)]
        elif mode == "positive":
            idx = idx[(f["unique"] == 1)]
        elif mode == "missing":
            idx = idx[(f["unique"] != 2)]
        elif mode != "all":
            raise ValueError("Which lessons?")
        rows.calib = np.concatenate([rows.calib, f["panel"][idx] % 5 == 4])
        rows.ids = np.concatenate([rows.ids, f["label"][idx]])
        for k in ("count", "x", "y", "points"):
            rows.data[k] = np.concatenate([rows.data[k], f[k][idx]])
        rows.mask = np.arange(K)[None, :] < rows.data["count"][:, None]
    return rows


def demo(root):
    torch.set_num_threads(1)
    result = {}
    for design in ("trial", "appearance"):
        folder = root / design
        dev = Rows(folder, "dev")
        for mode in ("small", "all", "positive", "missing"):
            rows = augment(Rows(folder, "train"), folder / "lessons.npz", mode)
            for seed in (FIT_SEED, FIT_SEED + 11):
                net, detail = fit(rows, seed, "shira", False, "none", 16)
                result[design + "-" + mode + "-" + str(seed)] = detail
                prediction = votes(dev, net)
                detail["dev"] = metrics = measures(prediction)
                name = "mixed-" + mode + "-" + str(seed)
                np.savez(folder / (name + ".npz"), **net)
                np.save(folder / (name + ".npy"), prediction)
                print(
                    design,
                    mode,
                    seed,
                    metrics["0"]["hits"],
                    [
                        (k, y["hits"], y["wrong"])
                        for k, y in metrics.items()
                        if k in ("0.7", "0.8", "0.9", "0.95")
                    ],
                    flush=True,
                )
                (root / "mixed.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("command", choices=["extract", "fit"])
    args = p.parse_args()
    if args.command == "extract":
        extract(args.root)
    else:
        demo(args.root)
