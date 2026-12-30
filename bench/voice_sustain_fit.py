"""Fit smooth end-envelope corrections to cl15's own denoised speech.

The frozen source cache also allows a cheaper pre-flow comparison. This
control overestimates the transfer of higher-frequency corrections because
it omits stochastic detail contributed by the residual solver.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from bench.voice_clock import ROOT, digest
from bench.voice_links import save
from bench.voice_sustain_data import load
from bench.voice_sustain_features import (
    CENTERS,
    LENGTH,
    OFFSETS,
    PHASE,
    cues,
    curve,
    lookup,
    profile,
)
from scripts.speech_shards import restore


def tracks(data, observed):
    for i, text in enumerate(data["text"]):
        end = lookup(text)
        if end is None:
            continue
        baseline = profile(restore(data["prior"][i]))
        truth = profile(restore(data["target"][i]))
        if baseline is None or truth is None:
            continue
        actual = profile(restore(observed[i]))
        if actual is None or abs(actual.last - baseline.last) > 4:
            continue
        if (
            abs(truth.last - baseline.last) > 7
            or truth.length < 5
            or baseline.length < 5
            or actual.length < 5
        ):
            continue
        # The acoustic anchor is available at inference from the prior.
        # Use the same frame for the solved spectrum to account for flow deltas.
        y = truth.window() - actual.bands[baseline.last + OFFSETS]
        x = cues(end, baseline)
        yield i, end, baseline, x, y


def smooth_targets(raw):
    # Four soft temporal bins with reduced leverage of either endpoint.
    weight = PHASE * np.r_[0.4, 0.6, 0.8, np.ones(len(OFFSETS) - 5), 0.6, 0.35][:, None]
    vals = np.einsum("ntb,tk->nkb", np.clip(raw, -17.0, 17.0), weight)
    return vals / weight.sum(0)[None, :, None]


def regress(x, y, ridge=60.0, steps=5):
    """Independent robust ridge fits, sharing the same onset taper and phase knots."""
    if x.ndim != 2 or y.ndim != 3 or len(x) != len(y) or not len(x):
        raise ValueError("unaligned feature and target matrices")
    a = x.astype(np.float64)
    b = y.reshape(len(y), -1)
    penalty = np.eye(a.shape[1]) * ridge
    # A common intercept absorbs any constant residual of the frozen graph.
    penalty[0, 0] = 0.06 * ridge
    coefs = []
    for column in b.T:
        weights = np.ones(len(b))
        for _ in range(steps):
            design = a.T * weights
            p = np.linalg.solve(design @ a + penalty, design @ column)
            diff = np.abs(column - a @ p)
            weights = np.minimum(1.0, 3.5 / np.maximum(diff, 1.0e-6))
        coefs.append(p)
    return (
        np.asarray(coefs)
        .T.reshape(a.shape[1], *y.shape[1:])
        .round(5)
        .astype(np.float32)
    )


def digest_matrix(w):
    return hashlib.sha256(np.asarray(w, dtype="<f4").tobytes()).hexdigest()


def score(y, gains):
    relevant = (OFFSETS >= -9) & (OFFSETS <= 0)
    diff = (y - gains)[:, relevant, :]
    return {
        "band_mae_db": float(np.round(np.mean(np.abs(diff)), 4)),
        "bias_db": np.median(diff, axis=(0, 1)).round(4).astype(float).tolist(),
        "average_signed_db": float(np.round(np.mean(diff), 4)),
        "per_band_mae_db": np.mean(np.abs(diff), axis=(0, 1))
        .round(4)
        .astype(float)
        .tolist(),
        "per_utterance_gain_pct": float(
            np.round(
                100
                * np.mean(
                    np.abs(diff).mean((1, 2)) < np.abs(y[:, relevant, :]).mean((1, 2))
                ),
                2,
            )
        ),
    }


def run(a):
    data = load(a.cache, a.root)
    if a.flow:
        with np.load(a.flow, allow_pickle=False) as raw:
            if raw["source"].item() != digest(a.cache):
                raise ValueError("mismatched solved spectra")
            observed = raw["output"]
            if observed.shape != data["prior"].shape or observed.dtype != np.uint8:
                raise ValueError("bad solved spectra")
    else:
        observed = data["prior"]
    rows = list(tracks(data, observed))
    indices = [r[0] for r in rows]
    kind = np.asarray([r[1].kind for r in rows])
    words = np.asarray([r[1].word for r in rows])
    x = np.stack([r[3] for r in rows])
    y = np.stack([r[4] for r in rows]).astype(np.float64)
    train = data["split"][indices] == "train"
    valid = data["split"][indices] == "valid"
    if np.any(train & valid) or not np.all(train | valid):
        raise ValueError("unexpected speech partition")
    w = regress(x[train], smooth_targets(y[train]))
    if not np.isfinite(w).all():
        raise ValueError("non-finite fit")
    np.savez(a.weights, w=w, source=data["source"])
    summary = {}
    for key, select in [
        ("train", train),
        ("valid", valid),
        ("new_ending", valid & ~np.isin(words, words[train])),
        *((k, valid & (kind == k)) for k in ("pair", "vowel", "stop")),
    ]:
        ids = np.flatnonzero(select)
        pred = [
            PHASE @ (rows[j][3] @ w.reshape(len(w), -1)).reshape(w.shape[1:])
            for j in ids
        ]
        summary[key] = {
            "items": int(select.sum()),
            "original": score(y[select], 0.0),
        }
        for mode, factor in [("soft", 0.65), ("full", 1.0)]:
            gain = np.stack(
                [
                    curve(rows[j][1], rows[j][2], p, factor)
                    for j, p in zip(ids, pred, strict=True)
                ]
            )
            summary[key][mode] = score(y[select], gain)
        print(
            key,
            len(ids),
            *[summary[key][m]["band_mae_db"] for m in ("original", "soft", "full")],
            flush=True,
        )
    report = {
        "cache": digest(a.cache),
        "solved": digest(a.flow) if a.flow else None,
        "weights": digest_matrix(w),
        "coefficients": w.size,
        "shape": list(w.shape),
        "source": str(data["source"]),
        "band_centres": CENTERS.tolist(),
        "available": {k: int(np.sum(data["split"] == k)) for k in ("train", "valid")},
        "window_frames": LENGTH,
        "scope": "Separate cl15 splits, free duration, aligned acoustic release in synthetic training sources. Gain is scored analytically before interpolation to 100 bands. Neither PCM nor an ASR score.",
        "validation": summary,
    }
    save(a.out, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--flow", type=Path)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
