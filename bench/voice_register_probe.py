"""Measure the mismatch between original and cl15 pitch on one shared clock.

Neither the text nor the PCM of the private training takes is exported.
The small frequency traces used by training remain in memory only.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from bench.voice_clock import ROOT, digest
from bench.voice_continuity import levels, mono, pitch_track
from bench.voice_dialogue import render
from bench.voice_flow_probe import SEED, data, paired, voice
from bench.voice_links import save
from bench.voice_phrase_metrics import average, board, portions
from bench.voice_turn_fit import DIRECT, HOP
from shira.mel_cadence import confidence
from shira.mel_emphasis import SOURCE


def track(x, n):
    """Place waveform pitch, validity and relative level on the 512-sample clock."""
    m = mono(x, 24000)
    e, threshold = levels(m)
    f = pitch_track(m, threshold)
    if not len(f) or n <= 0:
        raise ValueError("empty pitch alignment")
    voiced = (f > 105) & (f < 462)
    contour = 12.0 * np.log2(np.where(voiced, f, 245.0) / 245.0)
    timing = (512 * np.arange(n) + 256.0) / 24.0
    center = 20.0 + 10.0 * np.arange(len(f))
    levels0 = 5.0 + 10.0 * np.arange(len(e))
    z = gaussian_filter1d(contour, 1.9)
    w = gaussian_filter1d(voiced * 1.0, 1.9)
    tilt = gaussian_filter1d(e, 1.9)
    return np.column_stack(
        [
            np.interp(timing, center, z / np.maximum(w, 0.04)),
            np.interp(timing, center, w),
            np.interp(timing, levels0, tilt - np.percentile(e, 90)),
        ]
    ).astype("f")


def weighted(x, w):
    return (x * w).sum() / max(w.sum(), 1.0e-3)


def signature(x, w):
    z = w.cumsum()
    a = min(15.0, w.sum() / 3.0)
    first = weighted(x, w * (z <= a))
    last = weighted(x, w * (z > w.sum() - a))
    m = weighted(x, w)
    return {
        "level": m,
        "start": first,
        "end": last,
        "slope": last - first,
        "spread": weighted((x - m) ** 2, w) ** 0.5,
    }


def covariance(x, y, w):
    m = weighted(x, w)
    k = weighted(y, w)
    z = weighted((x - m) * (y - k), w)
    v = weighted((x - m) ** 2, w)
    return {
        "gain": z / max(v, 0.01),
        "correlation": z / max(0.01, v * weighted((y - k) ** 2, w)) ** 0.5,
        "mae": weighted(np.abs(x - y), w),
    }


def inspect(source, synth, q):
    """Compare on shared voiced mass. Do not use the quiet unvoiced tails."""
    if (
        source.shape != synth.shape
        or source.shape != (len(q), 3)
        or q.shape[1:] != (4,)
    ):
        raise ValueError("unmatched traces")
    weight = source[:, 1] * synth[:, 1] * confidence(q)
    if weight.sum() < 4.0:
        return {}
    prior = q[:, 0] * 12.0 / (4.0 * np.log(2.0))
    x = source[:, 0]
    y = synth[:, 0]
    return {
        "reference": signature(x, weight),
        "clock": signature(y, weight),
        "control": signature(prior, weight),
        "control_to_clock": covariance(prior, y, weight),
        "control_to_reference": covariance(prior, x, weight),
        "clock_to_reference": covariance(y, x, weight),
    }


def summary(rows, root):
    if not rows or any(r["part"] not in ("train", "dev") for r in rows):
        raise ValueError("unexpected reference split")
    quality = {"reference": [r["phrase"] for r in rows]}
    timing = {"reference": [r["timing"] for r in rows]}
    report = {
        "version": 1,
        "source": SOURCE,
        "direct": digest(root / DIRECT),
        "seed": SEED,
        "parts": dict(Counter(r["part"] for r in rows)),
        "reference": average(quality, timing)["reference"],
    }
    for part in ("train", "dev", "combined"):
        paired_rows = [
            r["stats"]
            for r in rows
            if r["stats"] and (r["part"] == part or part == "combined")
        ]
        if not paired_rows:
            raise ValueError("no paired pitch on reference split")
        report[part] = {
            "pairs": len(paired_rows),
            **{
                k: {
                    m: round(float(np.mean([r[k][m] for r in paired_rows])), 6)
                    for m in fields
                }
                for k, fields in paired_rows[0].items()
            },
        }
    return report


def assess(split, t, d, raw, q, trace):
    """Record aggregate acoustic measurements from paired voiced traces."""
    return {
        "part": split,
        "stats": inspect(trace[:, :3], trace[:, 3:], q.astype("f")),
        "phrase": portions(raw),
        "timing": board(
            t.replace("+", ""), HOP * np.r_[0, d.cumsum()], mono(raw, 24000)
        ),
    }


def examples(base, root, takes):
    v = voice(base)
    for j, g, s, t, ids, h, d, _, raw in data(root, takes):
        if g not in ("train", "dev"):
            continue
        c, p = paired(v, s, t, ids, h, d)
        # Keep the same precision as the training pairs.
        w = render(v.synth, c, p, SEED + j, int(d.sum())).astype("f2").astype("f")
        q = v.dialogue.estimate(c).astype("f2").astype("f")
        signal = v.synth.voc.render(w)
        if len(signal) != len(raw):
            raise ValueError("different sample clocks")
        trace = np.column_stack((track(raw, len(q)), track(signal, len(q))))
        yield assess(g, t, d, raw, q, trace)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--takes", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument(
        "--out", type=Path, default=Path("reports/voice_register_probe.json")
    )
    a = p.parse_args()
    scores = []
    for row in examples(a.base, a.root, a.takes):
        scores.append(row)
        if len(scores) % 16 == 0:
            print(len(scores), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save(a.out, summary(scores, a.root))


if __name__ == "__main__":
    main()
