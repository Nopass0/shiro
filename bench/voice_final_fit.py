"""Fit a reference clock for Russian unstressed word endings on CPU.

The training target is an aligned word spoken *inside* a sentence, without
neighbouring punctuation. Exclude every direct take during fitting. Verify
against cl15's disjoint validation text partition and the direct subset.
Measure transfer to synthesized endings separately in bench.voice_final.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from bench.voice_clock import ROOT, digest, entries
from bench.voice_links import save
from shira.mel_final import KIND, features

SEED = 948823


def examples(root, report):
    rng = np.random.default_rng(SEED)
    shards = json.loads(report.read_text())["shards"]
    for group, part, _, row in entries(root, shards):
        t = row["stress"]
        direct = group == "direct"
        if not direct:
            if row["alignment"] < 0.72 or row["cer"] > 0.04 or not 15 <= len(t) <= 112:
                continue
            if part == "train" and rng.random() > 0.38:
                continue
        d = row["dur"]
        for match in re.finditer(r"[+а-яё]+", t):
            a, b = match.span()
            word = match[0]
            letters = word.replace("+", "")
            if (
                not 3 <= len(letters) <= 15
                or b + 1 >= len(t)
                or t[b] != " "
                or a <= 1
                or t[a - 1] != " "
            ):
                continue
            if word.count("+") + word.count("ё") != 1 or any(
                c not in KIND for c in letters
            ):
                continue
            spans = [int(v) for c, v in zip(word, d[a:b], strict=True) if c != "+"]
            if min(spans) < 2 or max(spans) > 22 or sum(spans) > 10 * len(spans):
                continue
            yield (
                ("direct" if direct else part),
                features(word),
                np.asarray(spans, dtype="f"),
            )


def fit(x, y):
    """Huber IRLS on log duration, ridge on all terms including intercepts."""
    z = np.log(y + 0.4)
    eye = np.eye(x.shape[1]) * 220
    w = np.zeros(x.shape[1])
    for _ in range(7):
        delta = np.abs(z - x @ w)
        trust = np.minimum(1.0, 0.38 / np.maximum(delta, 0.01))
        wx = x.T * trust
        w = np.linalg.solve(wx @ x + eye, wx @ z)
    return w.astype("f")


def train(root):
    report = root / "cl15/report.json"
    rows = defaultdict(list)
    for split, x, y in examples(root, report):
        rows[split].append((x, y))
    arrays = {
        group: (np.vstack([x for x, _ in data]), np.concatenate([y for _, y in data]))
        for group, data in rows.items()
    }
    coeff = fit(*arrays["train"])
    median = float(np.median(arrays["train"][1]))
    result = {
        "manifest": digest(report),
        "sample_seed": SEED,
        "median_train_frames": median,
        "weights": np.round(coeff.astype(float), 6).tolist(),
    }
    for name, (x, y) in arrays.items():
        z = np.exp(x @ coeff) - 0.4
        result[name] = {
            "words": len(rows[name]),
            "letters": len(y),
            "median_mae": float(np.abs(y - median).mean()),
            "fit_mae": float(np.abs(y - z).mean()),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument(
        "--out", type=Path, default=Path("reports/voice_final_fit.json")
    )
    args = parser.parse_args()
    save(args.out, train(args.source))


if __name__ == "__main__":
    main()
