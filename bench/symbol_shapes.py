"""Fit compact appearance references using the existing glyph training split."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from bench.train_glyphs import atlas, fluent
from shira.glyph_vocab import NAMES
from shira.glyphs import Glyphs, _describe_pixels

D = 384
REFS = 4


def library(folder):
    cv2.setNumThreads(1)
    folder.mkdir(exist_ok=True, parents=True)
    net = Glyphs(Path("models"))
    packs = {}
    for mode, reader in (
        ("fluent", fluent(Path("data/raw/fluent.tgz"))),
        ("atlas", atlas(Path("data/cache/atlas"), dual=False)),
    ):
        rows = [(k, x) for held, k, x in reader if not held and k > 0]
        labels = np.array([k for k, x in rows], np.int32)
        tiles = np.stack([x for k, x in rows])
        pr, vec = _describe_pixels(net.net, tiles)
        ok = pr[np.arange(len(pr)), labels] > 0.12
        print(mode, len(labels), int(ok.sum()), len(set(labels[ok])), flush=True)
        packs[mode] = (labels[ok], vec[ok])
        if mode == "fluent":
            np.savez(folder / "fluent.npz", labels=labels, tiles=tiles)
    return packs


def choose(pool, count):
    # Facility location with a coverage baseline instead of taking four
    # near-identical variants of the most prevalent rendering.
    if not len(pool):
        return []
    similarity = pool @ pool.T
    seen = np.zeros(len(pool), np.float32) + 0.35
    result = []
    for _ in range(count):
        gain = (np.maximum(similarity - seen, 0) ** 2).sum(1)
        k = int(gain.argmax())
        if gain[k] < 0.01:
            break
        result.append(pool[k])
        seen = np.maximum(seen, similarity[k])
    return result


def build(folder):
    packs = library(folder)
    bank = np.zeros((len(NAMES), REFS, D), np.float32)
    for label in range(1, len(NAMES)):
        buckets = [v[y == label] for y, v in packs.values()]
        get = [min(2, len(a)) for a in buckets]
        if get[0] < 2:
            get[1] += 2 - get[0]
        elif get[1] < 2:
            get[0] += 2 - get[1]
        result = []
        for a, n in zip(buckets, get, strict=True):
            result.extend(choose(a, n))
        if result:
            bank[label, : len(result)] = result
    scale = np.maximum(np.max(np.abs(bank), axis=2, keepdims=True), 1.0e-8)
    q = np.rint(bank * 127 / scale).clip(-127, 127).astype(np.int8)
    print(Counter(np.any(q, 2).sum(1).tolist()))
    np.save(folder / "bank.npy", q)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    build(args.folder)
