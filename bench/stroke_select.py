"""Select a classifier and point calibration on the three development sources."""

from __future__ import annotations

import argparse
import json
import shutil
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from bench.stroke_fit import SPECS

SUBSET = ("tail", "stable", "new", "reference")
DEVELOPMENT = ("dev", "lucide", "native")
PROB = (0.77, 0.80, 0.83, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96)
LOCAL = (0.25, 0.40, 0.50, 0.60, 0.70)
COMPETE = (0.20, 0.35, 0.45, 0.55, 0.65)


def signature(path):
    return sha256(path.read_bytes()).hexdigest()


def pairs(data, c, d, b):
    h, p, a, q, _ = data.T
    active = (p >= c) & (a > d) & (q <= b)
    return int(h[active].sum()), int((1 - h[active]).sum())


def combinations(path, name):
    inputs = [
        np.load(path / f"{part}-{name}.npy", allow_pickle=False) for part in DEVELOPMENT
    ]
    if [len(v) for v in inputs] != [213, 2046, 270]:
        raise ValueError("Unexpected validation set")
    for r in product(PROB, LOCAL, COMPETE):
        os, svg, nt = [pairs(z, *r) for z in inputs]
        if os[1] > 2 or svg[1] > 14 or nt[1] > 0 or os[0] < 74:
            continue
        utility = sum(
            (h - 12 * e) / n
            for (h, e), n in zip((os, svg, nt), (213, 1306, 180), strict=True)
        )
        yield {
            "model": path.name,
            "rank": name,
            "limits": r,
            "windows": os,
            "lucide": svg,
            "native": nt,
            "utility": round(utility, 7),
        }


def order(row):
    c, d, b = row["limits"]
    return -row["utility"], -c, -d, b, row["model"], row["rank"]


def challenge(root):
    out = []
    for item in SUBSET:
        folder = root / (item + "-20571")
        if not (folder / "refit.json").is_file():
            raise ValueError(f"{item} not done")
        for file in sorted(folder.glob("rank-*.npz")):
            key = file.stem[5:]
            rows = list(combinations(folder, key))
            if rows:
                out.append(min(rows, key=order))
    return sorted(out, key=order)


def record(root, log, export=None):
    def read(f):
        return json.loads(f.read_bytes())

    results = challenge(root)
    for row in results[:8]:
        print(row, flush=True)
    final = results[0]
    base = root / final["model"]
    weights = {
        "window_strokes.onnx": base / "glyphs.onnx",
        "window_symbol.npz": base / f"rank-{final['rank']}.npz",
    }
    data = {
        "stage": "development",
        "selection": results,
        "grid": [PROB, LOCAL, COMPETE],
        "sha256": {k: signature(v) for k, v in weights.items()},
        "classifier": {},
        "offline": {},
        "point": {},
        "sources": {k: read(root / (k + "-strokes.json")) for k in ("train", "dev")},
    }
    for item in ("original", *SPECS):
        name = "original" if item == "original" else item + "-20571"
        folder = root / name
        if item != "original":
            info = read(folder / "log.json")
            if info["epochs"][-1]["step"] != info["steps"]:
                raise ValueError(item + " incomplete")
            data["classifier"][item] = info
        data["offline"][item] = {
            scene: read(root / f"score-{scene}-{name}.json") for scene in DEVELOPMENT
        }
        if item in SUBSET:
            data["point"][item] = read(folder / "refit.json")
    log.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if export is not None:
        for k, v in weights.items():
            shutil.copyfile(v, export / k)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    record(args.root, args.report, args.export)
