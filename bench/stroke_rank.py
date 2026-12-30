"""Re-fit the 998-parameter selector, keeping distinct pages for calibration.

Development data only. Build and cache the 39 features once per image.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch

from bench.stroke_data import samples
from bench.stroke_matrix import RANK, prepared, records
from bench.symbol_fit import fit, votes
from bench.symbol_lessons import generate
from bench.symbol_refit import fit_gate
from shira.glyph_dense import dense_candidates
from shira.glyph_vocab import NAMES
from shira.glyphs import Glyphs
from shira.symbol import K, embeddings, geometry, load_model

SPLITS = ("train", "native", "lucide", "dev", "extra")
LOOPS = 108


def novel(root, path):
    g = Glyphs(path)
    for frame in range(LOOPS):
        family = frame % 4
        if family < 3:
            x, y, _ = samples(root, family)
            x = x[:, -1]
        else:
            with np.load(root / "legacy.npz", allow_pickle=False) as z:
                x, y = z["svg_x"], z["svg_y"]
        gallery = {int(i): x[y == i] for i in np.unique(y) if i}
        frame_id = frame + 48200
        canvas, truth, missing = generate(gallery, frame_id)
        h, w = canvas.shape[:2]
        items = dense_candidates(g, canvas, 180)
        s = geometry(items, (w, h)) if items else None
        for key in (*truth, *missing[:18]):
            bounds = truth.get(key, [])
            good = np.zeros(len(items), bool)
            if len(bounds) == 1 and items:
                a, b, c, d = bounds[0]
                px, py = s.pts.T
                good = (a <= px) & (px < c) & (b <= py) & (py < d)
            yield str(frame), key, len(bounds), s, good


def build(root, section, path):
    if section not in SPLITS:
        raise ValueError("Invalid development section")
    it = (
        novel(root, path)
        if section == "extra"
        else records(*prepared(root, section), path)
    )
    feats = []
    for group, label, n, s, hit in it:
        mask = n == 1
        if label and s is not None:
            m, loc = embeddings(s, NAMES[label])
            pts = s.pts[loc]
            y = hit[loc]
        else:
            m = np.zeros((0, 39), np.float32)
            pts = np.zeros((0, 2), np.float32)
            y = np.zeros(0, bool)
        gap = K - len(y)
        calib = sha256(("stroke4-" + group).encode()).digest()[0] < 57
        feats.append(
            (
                label,
                calib,
                mask,
                len(y),
                np.pad(m, ((0, gap), (0, 0))),
                np.pad(pts, ((0, gap), (0, 0))),
                np.pad(y, (0, gap)),
            )
        )
    fields = ("label", "calib", "positive", "count", "x", "points", "y")
    payload = {
        k: np.stack(v) for k, v in zip(fields, zip(*feats, strict=True), strict=True)
    }
    print(path.name, section, len(feats), int(payload["y"].any(1).sum()), flush=True)
    np.savez(path / (section + ".npz"), **payload)


class Dataset:
    def __init__(self, path, sources, mode="all", gate=False):
        collected = []
        for name in sources:
            with np.load(path / (name + ".npz"), allow_pickle=False) as f:
                keep = np.ones(len(f["count"]), bool)
                if name == "extra" and mode == "positive" and not gate:
                    keep = f["positive"]
                collected.append({k: f[k][keep] for k in f})
        self.data = {k: np.concatenate([v[k] for v in collected]) for k in collected[0]}
        self.ids = self.data["label"]
        self.calib = self.data["calib"]
        self.mask = np.arange(K)[None, :] < self.data["count"][:, None]
        self.meta = self.ids

    def features(self, table):
        assert table is None
        return self.data["x"]


def run(path):
    devs = {name: Dataset(path, [name]) for name in ("native", "lucide", "dev")}
    gate = Dataset(path, ["train", "extra"])
    baseline = load_model(RANK)
    models = {"as_is": baseline, "gate": fit_gate(gate, baseline)}
    report = {}
    for num in (2691, 2702):
        for mode in ("positive", "all", "real"):
            src = ["train"] if mode == "real" else ["train", "extra"]
            train = Dataset(path, src, mode)
            key = mode + str(num)
            net, stats = fit(train, num, "shira", False, "none", 16)
            models[key] = fit_gate(gate, net)
            report[key] = stats
    for key, net in models.items():
        np.savez(path / ("rank-" + key + ".npz"), **net)
        brief = []
        for scene, dev in devs.items():
            data = votes(dev, net)
            np.save(path / (scene + "-" + key + ".npy"), data)
            h, p, a, b, _ = data.T
            show = (p >= 0.86) & (a > 0.50) & (b <= 0.55)
            brief.append([int(h[show].sum()), int((1 - h[show]).sum())])
        print(path.name, key, *brief, flush=True)
    (path / "refit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model")
    p.add_argument("--build", nargs="*", choices=SPLITS)
    p.add_argument("--fit", action="store_true")
    a = p.parse_args()
    if a.root.resolve().is_relative_to(Path.cwd().resolve()):
        p.error("Use a private cache directory")
    folder = a.root / a.model
    if folder.resolve().parent != a.root.resolve():
        p.error("Expected a subdirectory")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    for subset in a.build or ():
        build(a.root, subset, folder)
    if a.fit:
        run(folder)
