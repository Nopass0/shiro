"""Choose one icon checkpoint on Windows development and Bootstrap scenes."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from shira.symbol import CUT, DIRECT, OTHER, load_model

SHORTLIST = {
    "local-none-shira-2691": "panels",
    "mixed-small-2691": "augment",
    "mixed-all-2691": "augment",
    "v2-positive": "recal",
}
PROB = (0.70, 0.75, 0.80, 0.84, 0.86, 0.90, 0.94, 0.96)
MIN = (0.25, 0.50, 0.70)
MAX = (0.15, 0.30, 0.55)


def accepted(rows, cut, direct, other):
    hit, p, a, b = rows.T[:4]
    show = (p >= cut) & (a > direct) & (b <= other)
    return int((show & (hit == 1)).sum()), int((show & (hit == 0)).sum())


def rank(root):
    for kind in ("trial", "appearance"):
        base = root / kind
        for model, sub in SHORTLIST.items():
            windows = np.load(base / (model + ".npy"), allow_pickle=False)
            icons = np.load(
                base / sub / ("bootstrap-" + model + ".npy"), allow_pickle=False
            )
            if windows.shape != (213, 5) or icons.shape != (2304, 10):
                raise ValueError("Wrong development split")
            pos = int((icons[:, 0] == 1).sum())
            if pos != 1440:
                raise ValueError("Expected 40 single targets per panel")
            options = []
            for limits in product(PROB, MIN, MAX):
                h, w = accepted(windows, *limits)
                z, e = accepted(icons[:, 1:], *limits)
                if w <= 2 and e <= 15:
                    score = (h - 12 * w) / len(windows) + (z - 12 * e) / pos
                    options.append((score, limits, h, w, z, e))
            if options:
                u, cut, h, w, z, e = max(
                    options, key=lambda x: (x[0], x[1][0], -x[1][1], x[1][2])
                )
                yield {
                    "kind": kind,
                    "name": model,
                    "score": u,
                    "cut": cut,
                    "windows": [h, w],
                    "bootstrap": [z, e],
                    "valid": len(options),
                }


def selection(root, out, export=None):
    candidates = sorted(rank(root), key=lambda r: -r["score"])
    first = candidates[0]
    src = root / first["kind"] / (first["name"] + ".npz")
    print(*candidates, sep="\n")
    if first["kind"] != "trial" or (CUT, DIRECT, OTHER) != tuple(first["cut"]):
        raise ValueError("Runtime differs from selected configuration")
    load_model(src)
    if export:
        export.write_bytes(src.read_bytes())
    report = {
        "scope": "Development only. No selection on test days or Tabler.",
        "selection": candidates,
        "penalty": 12,
        "limits": [PROB, MIN, MAX],
        "chosen_sha256": sha256(src.read_bytes()).hexdigest(),
        "runs": {
            k: json.loads((root / k / "summary.json").read_bytes())
            for k in ("trial", "appearance")
        },
        "mixed": json.loads((root / "mixed.json").read_bytes()),
    }
    out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--export", type=Path)
    a = ap.parse_args()
    selection(a.root, a.out, a.export)
