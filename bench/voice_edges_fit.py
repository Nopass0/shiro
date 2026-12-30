"""Robust readout of early and late intonation on the cl15 reference clock.

Tap one sample per confidently voiced pair, from the exposed edge inward.
The original 24 kHz tracks are not needed or stored by this script.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from bench.voice_cadence_fit import SEED, cache_tracks, examples, tracks, verify
from bench.voice_clock import ROOT, digest
from bench.voice_links import save
from shira.mel import letters
from shira.mel_cadence import attack, landing
from shira.mel_edges import WEIGHTS, features, suggest, track
from shira.mel_emphasis import SOURCE

RIDGE = 1000.0
THRESHOLDS = (1.6, 2.5)


def aligned(a, b, side, elapsed):
    """Pair the first or last 14 voiced pairs in monotone order.

    Skip the opposite half, the centre of long clauses, or pairs more
    than 18 timeline steps apart. Holdouts never enter the solver.
    """
    step = 1 if side == 0 else -1
    vi = a[0][::step]
    ui = b[0][::step]
    n = min(14, len(vi) // 2, len(ui) // 2)
    vi, ui = vi[:n], ui[:n]
    usable = (elapsed[vi] <= 27) & (np.abs(vi - ui) < 18)
    return vi[usable], ui[usable]


def rows(data, split, *, evaluate):
    for i, (part, text, q, y) in enumerate(examples(data)):
        if split != part or len(text) < 3 or text[-1] not in ".!":
            continue
        a = track(q)
        b = track(y)
        if a is None or b is None:
            continue
        plain = text.replace("+", "")
        clock = data["d"][slice(*data["clock"][i : i + 2])]
        _, h, spans = letters(text, clock)
        moves = {}
        if evaluate:
            for mode in ("edges", "accent"):
                moves[mode] = suggest(mode, q, plain, h, spans)
        for side in (0, 1):
            x, _, elapsed, _ = features(q, plain, side, a)
            v, u = aligned(a, b, side, elapsed)
            if len(v) < 5:
                continue
            correction = (b[2] - b[3])[u, :2] - (a[2] - a[3])[v, :2]
            if evaluate:
                change = attack(q, h, spans) if side == 0 else landing(q, plain)
                moves["previous"] = (
                    np.column_stack(change)
                    if change is not None
                    else np.zeros((len(q), 2))
                )
            yield side, i, x[v], correction, {k: w[v] for k, w in moves.items()}


def fit(x, y, regularizer=RIDGE):
    """Huber IRLS, with a separate robust scale for each physical unit."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    matrix = np.zeros((x.shape[1], 2))
    penalty = regularizer * np.eye(x.shape[1])
    for _ in range(5):
        for j, limit in enumerate(THRESHOLDS):
            error = y[:, j] - x @ matrix[:, j]
            weight = limit / np.maximum(limit, np.abs(error))
            matrix[:, j] = np.linalg.solve(
                (x.T * weight) @ x + penalty, (x.T * weight) @ y[:, j]
            )
    return matrix


def stats(records, matrices, source):
    result = {}
    for side, label in enumerate(("first", "last")):
        selected = [row for row in records if row[0] == side]
        x = np.vstack([item[2] for item in selected]).astype("f").astype(float)
        y = np.vstack([item[3] for item in selected]).astype("f").astype(float)
        if matrices[side] is None:
            matrices[side] = np.round(fit(x, y), 5).astype("f")
        learned = matrices[side]
        residuals = {
            "unchanged": y,
            "linear_fit": y - x @ learned,
            **{
                key: y - np.vstack([r[4][key] for r in selected])
                for key in selected[0][4]
            },
        }
        ids = [r[1] for r in selected]
        result[label] = {
            "utterances": len(selected),
            "heldout_cl15": sum(source[i] == "valid" for i in ids),
            "voiced_pairs": len(x),
            "mae_semitones_db": {
                name: np.round(np.abs(d).mean(0), 6).tolist()
                for name, d in residuals.items()
            },
        }
    return result


def run(args):
    if args.cache.suffix != ".npz":
        raise ValueError("expected an .npz cache")
    if not args.cache.exists():
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        cache_tracks(args.cache, tracks(args.base, args.root))
    with np.load(args.cache, allow_pickle=False) as z:
        data = dict(z)
    source = verify(data, args.root)
    matrices = [None, None]
    metrics = {}
    for part in ("train", "valid", "direct"):
        selected = list(rows(data, part, evaluate=part != "train"))
        metrics[part] = stats(selected, matrices, source)
        print(part, metrics[part], flush=True)
    model = np.asarray(matrices)
    report = {
        "source": SOURCE,
        "manifest": digest(args.root / "cl15/report.json"),
        "readout_tracks": hashlib.sha256(data["q"].tobytes()).hexdigest(),
        "reference_tracks": hashlib.sha256(data["truth"].tobytes()).hexdigest(),
        "seed": SEED,
        "regularizer": RIDGE,
        "huber_thresholds": THRESHOLDS,
        "parameters": model.size,
        "metrics": metrics,
        "max_abs_difference_installed": float(np.max(np.abs(model - WEIGHTS))),
        "matrix_sha256": hashlib.sha256(model.tobytes()).hexdigest(),
    }
    save(args.out, report)
    if args.matrix:
        np.save(args.matrix, model)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--matrix", type=Path)
    p.add_argument("--out", type=Path, default=Path("reports/voice_edges_fit.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
