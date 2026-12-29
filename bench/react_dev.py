"""Calibration experiments confined to the development partition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bench.motion_early import events, stats
from bench.motion_eval import apply
from bench.react import DECISION, base, factors, predict, read, summary


def score_vector(x, pred, lead=0.0, dual=1.0, change=0.0, hist=0.0):
    u, cur, ahead, onset, offset = factors(pred)
    state = u + dual * (cur - u)
    return (
        state
        + lead * (ahead - state)
        + change * (onset - offset)
        + hist * (cur - pred[:, 1])
    )


def rates(v, rates):
    return np.array([np.quantile(v[:, i], 1 - r) for i, r in enumerate(rates)], "f")


def correct(old, v, thresholds, key_mix=1.0, yaw_mix=1.0):
    key, mouse = old
    k = key.copy()
    look = mouse.copy()
    decision = np.array(DECISION["keys"], dtype="f")
    # Matching prior emission rate is a control, not a tuned threshold.
    raw = v - thresholds
    k[:, [0, 4]] += key_mix * (raw[:, :2] - (key[:, [0, 4]] - decision[[0, 4]]))
    k = k.clip(0, 1)
    # Keep small rotations. Suppress a spurious turn by reducing the magnitude
    # below the event threshold, preserve sign/angle otherwise.
    yaw = look[:, 1] * DECISION["angles"][1]
    a = np.stack([-yaw, yaw], 1)
    combined = (1 - yaw_mix) * (a - 0.75) + yaw_mix * (raw[:, 2:] * 5)
    left = (combined[:, 0] >= 0) & (combined[:, 0] > combined[:, 1])
    right = (combined[:, 1] >= 0) & (combined[:, 1] >= combined[:, 0])
    look[:, 1] = (
        np.where(
            right,
            np.maximum(0.751, yaw),
            np.where(left, np.minimum(-0.751, yaw), yaw.clip(-0.749, 0.749)),
        )
        / DECISION["angles"][1]
    )
    return apply(k, look, DECISION)


def run(args):
    torch.set_num_threads(1)
    x, y, starts, _ = read(args.cache, "dev")
    old = base(x)
    baseline = apply(*old, DECISION)
    ref = stats(y, *baseline, starts)
    out = {"quiet": ref}
    freq = events(*baseline).mean(0)
    print("base", summary(ref), freq, flush=True)
    for path in args.weights:
        z, _cfg = predict(x, starts, path)
        for name, b, l, d in (
            ("direct", 0, 0, 0),
            ("factor", 1, 0, 0),
            ("early", 1, 0.38, 0),
            ("change", 1, 0, 0.55),
            ("stable", 1, 0, -0.5),
            ("future", 0, 1, 0),
        ):
            v = score_vector(x, z, lead=l, dual=b, change=d)
            thresholds = rates(v, freq)
            k, aim = correct(old, v, thresholds)
            stat = stats(y, k, aim, starts)
            tag = path.stem + "-" + name
            out[tag] = dict(threshold=thresholds.tolist(), **stat)
            print(tag, summary(stat), flush=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    run(p.parse_args())
