"""Prepare semantic and lexical features for short Russian reply matching."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.get_pairs import PINS
from shira.reply_match import feature, matrix, normalize, view
from shira.semantic import Meaning


def encode_pairs(items, model):
    texts = sorted({v for pair in items for v in pair[:2]})
    lookup = {s: i for i, s in enumerate(texts)}
    vectors = matrix(texts, model)
    views = [view(s) for s in texts]
    result = []
    for a, b, _ in items:
        i, j = lookup[a], lookup[b]
        result.append(feature(views[i], views[j], float(vectors[i] @ vectors[j])))
    return np.asarray(result, np.float32), np.asarray(
        [y for _, _, y in items], np.int32
    )


def news(model, folder, cache):
    cache.mkdir(parents=True, exist_ok=True)
    for key, sha in PINS.items():
        data = (folder / f"{key}.jsonl").read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("unexpected news pairs")
        rows = []
        for line in data.splitlines():
            d = json.loads(line)
            rows.append(
                (normalize(d["text_1"]), normalize(d["text_2"]), int(d["class"]))
            )
        x, y = encode_pairs(rows, model)
        print(key, x.shape, np.unique(y, return_counts=True), flush=True)
        np.savez(cache / f"{key}.npz", x=x, y=y)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--folder", type=Path, default=Path("data/raw/pairs"))
    a = p.parse_args()
    news(Meaning(a.base), a.folder, a.cache)
