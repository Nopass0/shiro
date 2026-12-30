"""Learn the reliability of an RGB flow estimate independently of mouse commands."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import warnings
from collections import deque
from pathlib import Path

import numpy as np

from bench.gain_data import PERIODS, POINTS, ROOT, select

WEIGHTS = ROOT / "models/flow_gain.bin"
INPUT = 12
HIDDEN = 10
PARAMETERS = HIDDEN * (INPUT + 1) + 2 * (HIDDEN + 1)


def geometry(v, f=51.0):
    """Small-angle rotation at the midpoint of each tracked displacement.

    For x,y in focal lengths the 2×2 rotation Jacobian is I + [x,y][x,y]^T.
    Its determinant is 1+x²+y². Translation and roll are left as residuals.
    """
    dx, dy, valid, err = v.transpose(2, 0, 1)
    x = (POINTS[None, :, 0] - 64.0 - 0.5 * dx) / f
    y = (POINTS[None, :, 1] - 36.0 - 0.5 * dy) / f
    det = 1.0 + x * x + y * y
    u = (dx * (1.0 + y * y) - x * y * dy) / det * 180.0 / np.pi / f
    t = (dy * (1.0 + x * x) - x * y * dx) / det * 180.0 / np.pi / f
    mask = (valid == 0) | (err > 20) | (abs(u) > 36) | (abs(t) > 32)
    u[mask] = np.nan
    t[mask] = np.nan
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        med = np.nanmedian(u, axis=1)
        mad = np.nanmedian(abs(u - med[:, None]), axis=1)
        pit = np.nanmedian(t, axis=1)
        pdev = np.nanmedian(abs(t - pit[:, None]), axis=1)
        count = np.isfinite(u).sum(axis=1)
        summaries = []
        xs = POINTS[:, 0]
        for ix in (
            np.arange(40) < 16,
            np.arange(40) >= 24,
            (xs < 55) | (xs > 85),
            (xs >= 40) & (xs < 90),
            xs < 63,
            xs >= 63,
        ):
            summaries.append(np.nanmedian(u[:, ix], axis=1))
        err_med = np.nanmedian(np.where(mask, np.nan, err), axis=1)
    return np.nan_to_num(
        np.stack((med, mad, pit, pdev, count, err_med, *summaries), axis=1)
    )


def feature(z):
    x = z[:, 6]
    sign = np.where(x < 0, -1.0, 1.0)[:, None]
    delta = z[:, 6:] - z[:, 0:1]
    a = np.c_[
        np.log1p(abs(x)) - 0.9,
        abs(z[:, 2]) * 0.25,
        z[:, [1, 3]] * 0.75 - 0.5,
        z[:, 4] / 20.0 - 1.0,
        z[:, 5] * 0.1,
        delta * sign * 0.66,
    ]
    return np.clip(a, -1.8, 2.5).astype("f4")


def integrate(yaw, p):
    """Net applied commands between two observations, excluding current input."""
    n = (len(yaw) - 1) // p
    return yaw[: p * n].reshape(-1, p).sum(1)


def fit(rows):
    import torch
    import torch.nn.functional as F

    from shira.optim import ShiraStep

    torch.set_num_threads(1)
    torch.manual_seed(54)
    x_all = []
    y_all = []
    volumes = {}
    for name, p, z, yaw in rows:
        r = integrate(yaw, p)
        x = z[:, 6]
        ok = (abs(x) > 1.4) & (abs(x) < 25) & (z[:, 4] >= 6)
        ratio = r[ok] / x[ok]
        good = (ratio > 0.63) & (ratio < 1.48)
        x_all.append(feature(z)[ok])
        y_all.append(np.c_[good, np.log(np.clip(ratio, 0.2, 3.0)).clip(-0.45, 0.45)])
        volumes[name] = volumes.get(name, 0) + len(good)
    data = torch.tensor(np.vstack(x_all), dtype=torch.float32)
    target = torch.tensor(np.vstack(y_all), dtype=torch.float32)
    net = torch.nn.Sequential(
        torch.nn.Linear(INPUT, HIDDEN), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, 2)
    )
    opt = ShiraStep(net.parameters(), lr=0.009)
    trace = []
    for i in range(150):
        opt.zero_grad()
        logits = net(data)
        quality = F.binary_cross_entropy_with_logits(logits[:, 0], target[:, 0])
        distance = ((target[:, 1] - logits[:, 1]).abs() * target[:, 0]).mean()
        loss = quality + distance * 2.0
        if i in (0, 24, 49, 99, 149):
            trace.append([i, round(float(loss.detach()), 6)])
        loss.backward()
        opt.step()
    weights = (
        torch.nn.utils.parameters_to_vector(net.parameters())
        .detach()
        .numpy()
        .astype("<f4")
    )
    blob = b"SFG1" + weights.tobytes()
    loaded = read(blob)
    assert (
        np.max(np.abs(predict(loaded, data.numpy()) - net(data).detach().numpy()))
        < 3e-5
    )
    return blob, {
        "parameters": len(weights),
        "bytes": len(blob),
        "samples": volumes,
        "good": int(target[:, 0].sum().item()),
        "epochs": 150,
        "seed": 54,
        "torch": torch.__version__,
        "optimizer": "ShiraStep",
        "loss_before_update": trace,
        "sha256": hashlib.sha256(blob).hexdigest(),
    }


def read(blob):
    if len(blob) != 4 + 4 * PARAMETERS or blob[:4] != b"SFG1":
        raise ValueError("flow gain format")
    a = np.frombuffer(blob, dtype="<f4", offset=4)
    if not np.isfinite(a).all() or np.any(abs(a) > 128):
        raise ValueError("flow gain weights")
    w, b, v, t = np.split(a, [INPUT * HIDDEN, (INPUT + 1) * HIDDEN, PARAMETERS - 2])
    return w.reshape(HIDDEN, INPUT), b, v.reshape(2, HIDDEN), t


def predict(net, features):
    w, b, v, t = net
    return np.tanh(features @ w.T + b) @ v.T + t


def reliability(net, z):
    b = predict(net, feature(z))
    ratio = np.exp(np.clip(b[:, 1], -0.32, 0.32))
    return 1 / (1 + np.exp(-np.clip(b[:, 0], -30.0, 30.0))), ratio


def observations(work, subset):
    for row in select()[subset]:
        name = row["episode"]
        with np.load(
            work / (name.replace("/", "_") + ".npz"), allow_pickle=False
        ) as data:
            if str(data["episode"]) != name or len(data["yaw"]) != row["count"]:
                raise ValueError("wrong motion cache")
            for p in PERIODS:
                z = geometry(data[f"lk{p}"])
                yield name, p, z, data["yaw"].copy()


class Estimator:
    """Recency-weighted consensus of past observations. No reset on a gain change."""

    def __init__(self, window=24, mass=2.6):
        self.samples = deque(maxlen=window)
        self.log_gain = 0.0
        self.mass = mass

    def update(self, value, weight):
        if not (0.20 < value < 4.0 and 0.0 < weight <= 1.0):
            return
        self.samples.appendleft((math.log(value), weight))
        seq = np.array(self.samples)
        y = seq[:, 0]
        q = seq[:, 1] * 0.93 ** np.arange(len(y))
        widths = np.abs(y[None, :] - y[:, None])
        scores = (widths < 0.19) * q[None, :]
        weights = scores.sum(1)
        ix = weights.argmax()
        if weights[ix] >= self.mass:
            m = float(np.sum(y * scores[ix]) / weights[ix])
            if abs(m - self.log_gain) > 0.12:
                self.log_gain = m
            else:
                self.log_gain = 0.92 * self.log_gain + 0.08 * m

    def value(self):
        return math.exp(self.log_gain)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    if args.output.exists() or args.weights.exists():
        ap.error("use fresh model and report paths")
    blob, stats = fit(observations(args.work, "train"))
    with args.weights.open("xb") as f:
        f.write(blob)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    main()
