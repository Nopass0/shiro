"""Minimize a weighted local cost for a coherent key and turn decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bench.motion_early import stats
from bench.motion_eval import apply
from bench.react import DECISION, base, sha, summary
from bench.react_joint import classify, dataset, multi, table

# Order is forward, jump, left, right, forward and signed turn, then the
# simultaneous forward, jump and signed turn. More overlap terms can be
# given a larger cost without training a classifier for each threshold.
TABLE = table()
FEATURES = multi()


def margins(
    raw,
    lead=0.0,
    pulse=0.0,
    cut=(0.43, 0.35, 0.38),
    pair=0.0,
    triple=0.0,
    quiet=0.0,
    scaling=1.0,
):
    p = raw[:, 12:24]
    if lead:
        p = p + (raw[:, 24:36] - p) * lead
    m = p @ FEATURES
    if pulse:
        m[:, :4] += raw[:, 36:] * pulse
    m -= np.array([*cut, cut[-1], 0.275, 0.275, 0.22, 0.22], np.float32)
    m *= np.array(
        [scaling, 1.35 * scaling, 1.0, 1.0, pair, pair, triple, triple], np.float32
    )
    idle = quiet * p[:, 0]
    return m, idle


def choose(m, idle):
    # 12-way argmax. Ties favour simpler gestures.
    values = m @ FEATURES.T
    values[:, 0] += idle
    return np.argmax(values, axis=-1)


def realize(old, actions):
    k, look = old
    k = k.copy()
    target = TABLE[actions]
    selected = target[:, 0] > 0.5
    k[:, 0] = np.where(selected, np.maximum(0.651, k[:, 0]), np.minimum(0.649, k[:, 0]))
    k[:, 4] = target[:, 1]
    key, yaw = apply(k, look, DECISION)
    z = yaw[:, 1]
    yaw[:, 1] = np.where(
        target[:, 2] > 0.5,
        np.minimum(z, -0.751),
        np.where(target[:, 3] > 0.5, np.maximum(z, 0.751), np.clip(z, -0.749, 0.749)),
    )
    return key, yaw


def log_eval(spec, raw, old, truth, begins):
    return stats(truth, *realize(old, choose(*margins(raw, **spec))), begins)


def spec_grid(mode):
    if mode == "start":
        for cut, cost in [
            ((0.43, 0.35, 0.38), 0.0),
            ((0.395, 0.32, 0.34), 0.2),
            ((0.415, 0.34, 0.345), 0.32),
            ((0.46, 0.37, 0.4), 0.18),
        ]:
            for pair, triple in [(0, 0), (0.18, 0.34), (0.4, 0.7)]:
                for lead, pulse in [(0.0, 0.0), (0.36, 0.12)]:
                    yield {
                        "cut": cut,
                        "quiet": cost,
                        "pair": pair,
                        "triple": triple,
                        "lead": lead,
                        "pulse": pulse,
                    }
    elif mode == "tune":
        for w, j, side in (
            (0.39, 0.33, 0.39),
            (0.415, 0.35, 0.4),
            (0.455, 0.35, 0.42),
            (0.475, 0.38, 0.44),
            (0.45, 0.38, 0.39),
            (0.44, 0.33, 0.405),
            (0.415, 0.345, 0.425),
        ):
            for idle in (0.0, 0.05, 0.10):
                for pair, triple in (
                    (0.0, 0.0),
                    (0.055, 0.09),
                    (0.11, 0.17),
                    (0.1, 0.32),
                ):
                    for lead, pulse in (
                        (0.0, 0.0),
                        (0.28, 0.12),
                        (0.05, 0.38),
                        (0.4, 0.0),
                    ):
                        yield {
                            "cut": (w, j, side),
                            "quiet": idle,
                            "pair": pair,
                            "triple": triple,
                            "lead": lead,
                            "pulse": pulse,
                        }
    else:
        raise ValueError(mode)


def dev(a):
    torch.set_num_threads(1)
    data, truth, starts = dataset(a.cache, "dev")
    old = base(data[1])
    ref = stats(truth, *apply(*old, DECISION), starts)
    print("before", summary(ref), flush=True)
    for path in a.weights:
        raw, cfg = classify(path, data)
        trial = {
            "weights": sha(path),
            "model": path.stem,
            "train": cfg,
            "baseline": ref,
            "runs": [],
        }
        highest = 0.0
        for spec in spec_grid(a.mode):
            m = log_eval(spec, raw, old, truth, starts)
            trial["runs"].append({"spec": spec, "dev": m})
            score = m["objective"] - max(0.0, m["idle"] - ref["idle"]) * 0.44
            if score > highest:
                print(path.stem, spec, summary(m), flush=True)
                highest = score
        out = a.cache / (path.stem + "-" + a.mode + ".json")
        out.write_text(json.dumps(trial, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument("--mode", default="start")
    dev(p.parse_args())
