"""Fit a compact spectral distinction for overlapping Russian vowel pairs.

Inputs are cl15 training shards only. No direct takes, dialogue recordings
or microphone input. The script returns aggregate diagnostics, never speech.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from bench.voice_clock import ROOT, digest, entries
from bench.voice_links import save
from scripts.speech_shards import restore
from shira.mel_groups import BAND_KNOTS, COEFFICIENTS, ROW_KNOTS, basis

PATTERNS = {
    "sibilant": (re.compile(r"[щшж](?:ее|ие)\b"), "ее", 8.0),
    "other": (re.compile(r"[бвгдзклмнпрстфхцч](?:ое|ие)\b"), "ое", 18.0),
}


def patch(mel, spans, start, end):
    """Use seven samples per letter, including the preceding consonant."""
    offsets = np.r_[0, spans.cumsum()]
    t = (
        np.concatenate(
            [
                np.linspace(offsets[i], offsets[i + 1], 7, endpoint=False)
                + 0.5 * spans[i] / 7
                for i in range(start, end)
            ]
        )
        - 0.5
    )
    t = np.clip(t, 0, len(mel) - 1)
    lo = np.floor(t).astype(int)
    hi = np.minimum(lo + 1, len(mel) - 1)
    w = (t - lo).astype("f")[:, None]
    return mel[lo] * (1 - w) + mel[hi] * w


def examples(root, manifest):
    for group, part, _, row in entries(root, manifest):
        if group == "direct" or row["alignment"] < 0.74 or row["cer"] > 0.045:
            continue
        text = row["stress"]
        plain = text.replace("+", "")
        spans = np.asarray(
            [d for c, d in zip(text, row["dur"], strict=True) if c != "+"]
        ).astype(int)
        for key, (pattern, suffix, _) in PATTERNS.items():
            m = pattern.search(plain)
            if m is None:
                continue
            a, b = m.span()
            d = spans[a:b]
            if d.min() < 2 or d.max() > 24:
                continue
            end = plain[b : b + 1]
            after = plain[b + 1 : b + 2]
            stop = not end or end in ".!?,"
            vowel = not stop and bool(after) and after in "оеаэыуюияё"
            x = np.r_[
                1.0,
                float(m[0].endswith(suffix)),
                [float(m[0][0] == c) for c in "жшщ"],
                float(stop),
                float(vowel),
                np.clip(np.log(d) - 1.75, -1.0, 1.0),
            ]
            # Round as in the pilot's local half-precision track cache.
            y = patch(restore(row["mel"]), spans, a, b).astype("f2").astype("f")
            yield key, part, x, y


def train(x, y, mask, ridge):
    """Profile the suffix predictor after controlling for letter durations,
    the consonant, punctuation and a following vowel. The constant is free.
    Smooth across frequency and alignment, then project to a small grid.
    """
    d = x[mask]
    penalty = np.eye(d.shape[1]) * ridge
    penalty[0, 0] = 0
    h = np.linalg.solve(d.T @ d + penalty, d.T)[1]
    field = np.einsum("i,ink->nk", h, y[mask])
    a = basis(ROW_KNOTS, 21)
    b = basis(BAND_KNOTS, 100)
    return np.linalg.pinv(a) @ field @ np.linalg.pinv(b).T


def check(x, y, mask, w):
    """Report ranking separately, including the small sibilant group."""
    field = basis(ROW_KNOTS, 21) @ w @ basis(BAND_KNOTS, 100).T
    proj = (y * field).reshape(len(y), -1).sum(1) / np.sum(field * field)
    pos = x[:, 1] > 0
    report = {}
    for part, keep in (("train", mask), ("valid", ~mask)):
        a = proj[keep & pos]
        b = proj[keep & ~pos]
        if not len(a) or not len(b):
            raise ValueError("missing contrast data")
        # Probability of correct pairwise ordering using this field alone.
        ordered = np.mean((a[:, None] > b) + 0.5 * (a[:, None] == b))
        report[part] = {
            "positive": len(a),
            "negative": len(b),
            "ordering": round(float(ordered), 6),
            "mean_difference": round(float(a.mean() - b.mean()), 6),
        }
    return report


def fit(root):
    rows = defaultdict(list)
    reference = root / "cl15/report.json"
    shards = json.loads(reference.read_text(encoding="utf8"))["shards"]
    for key, part, x, y in examples(root, shards):
        rows[key].append((part, x, y))
    data = {}
    fields = {}
    for key, items in rows.items():
        parts, x, y = zip(*items, strict=True)
        target = np.stack(y)
        target -= target[:, :, 5:78].mean(2, keepdims=True)
        target = gaussian_filter(target, (0, 1.3, 2.55))
        data[key] = np.stack(x), target, np.asarray(parts) == "train"
        fields[key] = train(*data[key], PATTERNS[key][-1])
    # Chosen during development. Soft sibilants have sparse support, so
    # constrain the spectral difference with the larger adjacent-vowel task.
    w = np.round(0.62 * fields["sibilant"] + 0.38 * 0.45 * fields["other"], 6).astype(
        "f"
    )
    report = {
        "manifest": digest(reference),
        "examples": {k: len(v) for k, v in rows.items()},
        "time_knots": ROW_KNOTS,
        "mel_knots": BAND_KNOTS,
        "sibilant_weight": 0.62,
        "other_weight": 0.38 * 0.45,
        "metrics": {k: check(*d, w) for k, d in data.items()},
        "max_abs_difference_installed": float(np.max(np.abs(w - COEFFICIENTS))),
        "parameters": int(w.size),
    }
    return w, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--matrix", type=Path)
    p.add_argument("--out", type=Path, default=Path("reports/voice_groups_fit.json"))
    a = p.parse_args()
    w, report = fit(a.root)
    save(a.out, report)
    if a.matrix:
        np.save(a.matrix, w)
    print(report["max_abs_difference_installed"], flush=True)


if __name__ == "__main__":
    main()
