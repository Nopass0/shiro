"""Learn 20 speaker-specific contour coefficients, keeping whole clauses together.

No waveform is retained. Training takes use the direct cl15 data partition
only, with all pick04 examples quarantined from this calibration. The older
cl15 synthesizer itself has seen part of these examples. Diagnostics on
synthetic targets and original recordings are reported separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench import voice_turn_register as reg
from bench.voice_cadence_fit import verify
from bench.voice_clock import ROOT, digest
from bench.voice_links import save
from bench.voice_turn import regions
from bench.voice_turn_fit import DIRECT
from shira.mel import letters
from shira.mel_emphasis import SOURCE

PROBES = np.linspace(0.03, 0.97, 25)


def direct(root):
    with np.load(root / DIRECT, allow_pickle=False) as f:
        rows = json.loads(f["manifest"].tobytes())["examples"]
    quarantine = {
        hashlib.sha256(f"pick04:{i}".encode()).hexdigest()[:16] for i in range(1024)
    }
    return {
        x["stress"]: ("other" if x["id"] in quarantine else x["split"]) for x in rows
    }


def dataset(data, groups, part):
    for i, split in enumerate(data["split"]):
        t = data["text"][i]
        label = "direct-" + groups[t] if split == "direct" else split
        if label != part:
            continue
        _, h, d = letters(t, data["d"][slice(*data["clock"][i : i + 2])])
        sl = slice(*data["cut"][i : i + 2])
        yield (
            i,
            t.replace("+", ""),
            h,
            d,
            data["q"][sl],
            data["truth"][sl],
            data["style"][i],
        )


def samples(entry):
    """Rank pairs within a single breath group, never across training examples."""
    _, t, _, d, q, y, style = entry
    f, w = reg.feature(q)
    target, tw = reg.feature(y)
    for idx, mark, ending, position in reg.chunks(t, d, q):
        a = np.flatnonzero(w[idx] > 0.58)
        b = np.flatnonzero(tw[idx] > 0.58)
        if min(len(a), len(b)) < 6:
            continue
        left, right = idx[a], idx[b]
        order = np.argsort(f[left], kind="stable")
        u = np.linspace(0, 1, len(order))
        p = np.interp(PROBES, u, f[left][order])
        pos = np.interp(PROBES, u, position[a][order])
        ref = np.quantile(target[right], PROBES)
        x = reg.design(p, pos, mark, ending, style)
        overlap = idx[(w[idx] > 0.58) & (tw[idx] > 0.58)]
        yield left, overlap, ref, x, ref - p


def solve(entries):
    rows = [k for e in entries for k in samples(e)]
    x = np.vstack([k[-2] for k in rows])
    y = np.concatenate([k[-1] for k in rows])
    knots = len(reg.NODES)
    d = np.diff(np.eye(knots), 2, axis=0)
    penalty = np.eye(reg.DIM)
    penalty[:knots, :knots] += 120 * d.T @ d + 20 * np.eye(knots)
    penalty[knots:, knots:] *= 270
    beta = np.zeros(len(penalty))
    for _ in range(8):
        w = 1.3 / np.maximum(1.3, abs(y - x @ beta))
        a = x.T * w
        beta = np.linalg.solve(a @ x + penalty, a @ y)
    return np.round(beta, 5).astype("f"), len(rows)


def stats(entries, model):
    """A proxy on the same durations. This cannot establish performance in PCM."""
    metrics = {k: [] for k in ("clock", "soft", "tone")}
    for entry in entries:
        _, t, h, d, q, y, style = entry
        if not list(regions(t)):
            continue
        qf, _ = reg.feature(q)
        truth, _ = reg.feature(y)
        used = list(samples(entry))
        for mode, errors in metrics.items():
            move = qf
            if mode != "clock":
                move = move + reg.shift(t, h, d, q, style, model, mode)[0]
            for idx, overlap, ref, *_ in used:
                f = np.quantile(move[idx], PROBES)
                errors.append(
                    [
                        np.mean(abs(f - ref)),
                        abs(f[12] - ref[12]),
                        abs((f[-3] - f[2]) - (ref[-3] - ref[2])),
                        f[12],
                        f[-3] - f[2],
                        np.mean(abs(move[overlap] - truth[overlap]))
                        if len(overlap)
                        else np.nan,
                        np.mean(np.abs(np.diff(move[idx]))),
                    ]
                )
    return {
        "phrases": len(entries),
        "groups": len(metrics["clock"]),
        "modes": {
            k: np.round(np.nanmean(v, axis=0), 5).tolist() for k, v in metrics.items()
        },
    }


def run(a):
    with np.load(a.tracks, allow_pickle=False) as f:
        data = dict(f)
    verify(data, a.root)
    groups = direct(a.root)
    train = list(dataset(data, groups, "direct-train"))
    model, pairs = solve(train)
    result = {
        "source": SOURCE,
        "manifest": digest(a.root / "cl15/report.json"),
        "direct": digest(a.root / DIRECT),
        "predictions": hashlib.sha256(data["q"].tobytes()).hexdigest(),
        "reference": hashlib.sha256(data["truth"].tobytes()).hexdigest(),
        "scope": "Train only on direct-train. All pick04 observations in direct-other, regardless of base-model split. Diagnostics on the original grapheme clock. No voice cloning or waveform cache in the model. Synthetic validation labels have a different speaker pitch distribution.",
        "training_groups": pairs,
        "ranks": len(PROBES),
        "coefficients": model.astype(float).round(5).tolist(),
        "columns": [
            "W1_st",
            "abs_median_error_st",
            "abs_span_error_st",
            "median_st",
            "span_st",
            "frame_mae_st",
            "step_st",
        ],
        "scores": {
            p: stats(list(dataset(data, groups, p)), model)
            for p in ("direct-train", "direct-valid", "direct-other", "valid")
        },
    }
    save(a.out, result)
    print(pairs, reg.DIM, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument(
        "--out", type=Path, default=Path("reports/voice_turn_register_fit.json")
    )
    run(p.parse_args())


if __name__ == "__main__":
    main()
