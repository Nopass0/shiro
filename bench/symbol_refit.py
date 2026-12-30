"""Separate the top-point objective from predicting whether to give a hint."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bench.symbol_fit import Rows, calibration, votes
from bench.symbol_lessons import augment
from shira.symbol import values


def get(folder, name):
    with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
        return {k: f[k] for k in f}


def fit_gate(train, base):
    entries = []
    for i in np.flatnonzero(train.calib & (train.ids > 0)):
        n = train.data["count"][i]
        if n:
            x = train.data["x"][i, :n]
            pts = train.data["points"][i, :n]
            j, _, signal, _ = values(base, x, pts)
            entries.append((signal, train.data["y"][i, j]))
    return {**base, "calib": calibration(entries)}


def calibration_grid(root):
    for directory in ("trial", "appearance"):
        folder = root / directory
        dev = Rows(folder, "dev")
        gate = augment(Rows(folder, "train"), folder / "lessons.npz", "all")
        for name in ("positive", "all", "small", "missing"):
            params = get(folder, "mixed-" + name + "-2691")
            net = fit_gate(gate, params)
            np.savez(folder / ("v2-" + name + ".npz"), **net)
            np.save(folder / ("v2-" + name + ".npy"), votes(dev, net))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    calibration_grid(args.root)
