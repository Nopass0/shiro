"""Align short windows of the frozen cl15 prior to usable phrase endings.

Build supervision for the last six letters, keeping complete earlier
phonetic context in the cached encoder vectors. A subsequent word is never
a training target. Compressed source spectra stay in the local cache.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bench.voice_clock import ROOT, digest
from bench.voice_coast import reader
from bench.voice_coast_fit import TAIL, dataset
from scripts.speech_shards import restore
from shira.mel import stretch

LEFT = 32
RIGHT = 8
WINDOW = LEFT + RIGHT


def aligned(row, stop, gap, d):
    """Only use actual source frames through the first quiet part of the gap."""
    observed = np.asarray(d, dtype="i8")
    if len(observed) != TAIL or gap < 6 or observed[-2] <= 0:
        raise ValueError("unexpected word alignment")
    k = int(np.sum(row["dur"][:stop]))
    n = int(observed[:-1].sum())
    x = np.zeros((WINDOW, 100), dtype=np.uint8)
    region = np.zeros(WINDOW, dtype="bool")
    start = max(0, k - LEFT, k - n)
    end = min(k + RIGHT, k + gap - 1, len(row["mel"]))
    if not start < k < end:
        raise ValueError("bad boundary")
    y = row["mel"][start:end]
    power = 10 * np.log10(np.exp(2 * restore(y)).sum(1))
    ref = np.percentile(power[: k - start], 85)
    i = 0
    for j, energy in enumerate(power[k - start :]):
        if i > 1 and energy > ref - 24:
            end = k + j
            break
        if energy < ref - 29:
            i += 1
    ix = slice(start - k + LEFT, end - k + LEFT)
    x[ix] = row["mel"][start:end]
    region[ix] = True
    return x, region


def geometry(d):
    """Restrict the convolution to the visible final context, no negative indices."""
    clip = np.asarray(d, dtype="i8").copy()
    clip[-1] = max(RIGHT, int(clip[-1]))
    n = int(clip[:-1].sum())
    i, p = stretch(clip)
    index = np.zeros(WINDOW, "i8")
    phase = np.zeros((WINDOW, 8), "f")
    mask = np.zeros(WINDOW, "f")
    dest = slice(max(0, LEFT - n), WINDOW)
    src = slice(max(0, n - LEFT), n + RIGHT)
    index[dest] = i[src]
    phase[dest] = p[src]
    mask[dest] = 1
    return index, phase, mask


def collect(a):
    data = reader(a)
    inputs = {}

    def capture(short, part, row, k, gap, d):
        if short in inputs:
            raise ValueError("duplicate prefix")
        x, m = aligned(row, k, gap, d)
        inputs[short] = (part, x, m, d)

    dataset(a.root, capture)
    if len(inputs) != len(data["short"]):
        raise ValueError("mismatching source size")
    samples = []
    for phrase, part, d in zip(
        data["short"], data["split"], data["observed"], strict=True
    ):
        label, x, m, spans = inputs[phrase]
        if part != label or not np.array_equal(spans, d):
            raise ValueError("mismatching source split")
        if not m[LEFT - 1] or not m.any():
            raise ValueError("absent terminal speech")
        samples.append((x, m))
    targets, mask = map(np.stack, zip(*samples, strict=True))
    np.savez(a.targets, targets=targets, region=mask, archive=digest(a.cache))
    print(
        "observed",
        len(targets),
        int(mask.sum()),
        a.targets.stat().st_size,
        digest(a.targets),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--base", type=Path, default=Path("models"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--targets", type=Path, required=True)
    collect(p.parse_args())


if __name__ == "__main__":
    main()
