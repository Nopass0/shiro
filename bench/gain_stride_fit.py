"""Fit the time between a jump request and the next gate from RGB summaries."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

FIRST, COUNT = 1765429, 640
HELD_AT = FIRST + 544
N, H = 24, 10
STEPS, SEED = 200, 427


def read(path):
    raw = np.loadtxt(path, delimiter=",", ndmin=2)
    if raw.shape[1] != N + 4 or not np.isfinite(raw).all():
        raise ValueError("features")
    if not (
        np.all(raw[:, :3] == raw[:, :3].astype(int))
        and np.all(np.abs(raw[:, 4:]) <= 2)
        and np.all((raw[:, 3] > 0) & (raw[:, 3] <= 460))
        and np.all((raw[:, 1] >= 0) & (raw[:, 1] < 6))
        and np.all((raw[:, 2] >= 0) & (raw[:, 2] < 460))
        and np.all(np.diff(raw[:, 0] * 8 + raw[:, 1]) > 0)
        and np.all((raw[:, 0] >= FIRST) & (raw[:, 0] < FIRST + COUNT))
    ):
        raise ValueError("training routes")
    return raw


def scores(t, y):
    error = np.abs(y - t)
    # Time from launch to the apex of y(t)=6.6t−11.5t² in 50 ms ticks.
    apex = 6.6 / (23 * 0.05)
    launch = np.rint(y - apex).clip(0, 8)
    dt = (t - launch) * 0.05
    return {
        "requests": len(t),
        "mae_ticks": round(float(np.mean(error)), 4),
        "p90_ticks": round(float(np.percentile(error, 90)), 4),
        "within_one_tick": int((error <= 1.0).sum()),
        "projected_clearance_at_least_068": int(
            ((6.6 * dt - 11.5 * dt * dt) >= 0.68).sum()
        ),
    }


def fit(raw):
    import torch

    from shira.optim import ShiraStep

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    train = raw[:, 0] < HELD_AT
    if not train.any() or train.all():
        raise ValueError("missing train or validation records")
    x = torch.from_numpy(raw[:, 4:].astype("f4"))
    t = torch.from_numpy(raw[:, 3].astype("f4"))
    net = torch.nn.Sequential(
        torch.nn.Linear(N, H), torch.nn.Tanh(), torch.nn.Linear(H, 1)
    )
    opt = ShiraStep(net.parameters(), lr=0.012)
    trace = []
    for epoch in range(STEPS):
        opt.zero_grad()
        delta = (net(x[train]).ravel() * 3 + 9) - t[train]
        loss = (1 + delta.square()).sqrt().mean() - 1
        if epoch in (0, 24, 49, 99, STEPS - 1):
            trace.append([epoch, round(float(loss.detach()), 6)])
        loss.backward()
        opt.step()
    y = (9 + net(x).detach().numpy().ravel() * 3).astype(float)
    data = (
        torch.nn.utils.parameters_to_vector(net.parameters())
        .detach()
        .numpy()
        .astype("<f4")
    )
    blob = b"SJS1" + data.tobytes()
    assert len(blob) == (N * H + 2 * H + 2) * 4
    report = {
        "parameters": len(data),
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "torch": torch.__version__,
        "seed": SEED,
        "optimizer": "ShiraStep",
        "updates": STEPS,
        "loss_before_update": trace,
        "source": {"first": FIRST, "routes": COUNT, "validation_first": HELD_AT},
        "rows": len(raw),
        "splits": {},
    }
    for split, mask in [("train", train), ("validation", ~train)]:
        target = raw[mask, 3]
        report["splits"][split] = {
            "routes_with_observations": len(np.unique(raw[mask, 0])),
            "fixed_three": scores(target, np.full(len(target), 3 + 6.6 / (23 * 0.05))),
            "fixed_five": scores(target, np.full(len(target), 5 + 6.6 / (23 * 0.05))),
            "train_median": scores(
                target, np.full(len(target), np.median(raw[train, 3]))
            ),
            "learned": scores(target, y[mask]),
        }
    return blob, report, y


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("report", type=Path)
    ap.add_argument("--predictions", type=Path)
    args = ap.parse_args()
    if (
        args.weights.exists()
        or args.report.exists()
        or (args.predictions and args.predictions.exists())
    ):
        ap.error("use fresh output paths")
    blob, report, y = fit(read(args.csv))
    report["data_sha256"] = hashlib.sha256(args.csv.read_bytes()).hexdigest()
    args.weights.open("xb").write(blob)
    with args.report.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    if args.predictions:
        with args.predictions.open("xb") as f:
            np.savetxt(f, y, fmt="%.9g")
    print(report)


if __name__ == "__main__":
    main()
