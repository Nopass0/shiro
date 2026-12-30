"""Learn time to contact from a short RGB history, without action acknowledgements."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

FIRST, COUNT = 1814487, 1408
SPLITS = ((0, 1024), (1024, 1216), (1216, 1408))
N, H = 69, 20
STEPS, SEED = 240, 780


def read(path):
    d = np.loadtxt(path, delimiter=",", ndmin=2)
    seed, gate, at, y = d[:, :4].T
    if d.shape[1] != N + 4 or not np.isfinite(d).all():
        raise ValueError("features")
    if not (
        np.all(d[:, :3] == d[:, :3].astype(int))
        and seed[0] >= FIRST
        and seed[-1] < FIRST + COUNT
        and np.all((gate >= 0) & (gate < 6))
        and np.all(np.diff(seed * 8 + gate) > 0)
        and np.all((at >= 0) & (at < 460))
        and np.all((y > 0) & (y < 460))
        and np.all(np.abs(d[:, 4:]) <= 2)
    ):
        raise ValueError("training range")
    return d


APEX = 6.6 / (23 * 0.05)


def projected(ticks, launch):
    flight = (ticks - launch) * 0.05
    return (6.6 * flight - 11.5 * flight**2) >= 0.68


def wait(y, threshold):
    return np.where(y[:, 1] >= threshold, np.floor(y[:, 0] - APEX + 0.5).clip(0, 8), 0)


def stats(ticks, launch):
    launch = np.broadcast_to(launch, ticks.shape)
    can = projected(ticks, 0)
    after = projected(ticks, launch)
    return {
        "requests": len(ticks),
        "delayed": int((launch > 0).sum()),
        "cleared": int(after.sum()),
        "rescued": int((~can & after).sum()),
        "harm": int((can & ~after).sum()),
    }


def fit(data):
    import torch
    from torch.nn import functional as F

    from shira.optim import ShiraStep

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    k = data[:, 0] - FIRST
    masks = [(a <= k) & (k < b) for a, b in SPLITS]
    train, cal, _ = masks
    x = torch.from_numpy(data[:, 4:].astype("f4"))
    t = data[:, 3]
    target = torch.tensor(t[train], dtype=torch.float32)
    late = torch.tensor((t[train] > 9.45), dtype=torch.float32)
    net = torch.nn.Sequential(
        torch.nn.Linear(N, H), torch.nn.Tanh(), torch.nn.Linear(H, 2)
    )
    opt = ShiraStep(net.parameters(), lr=0.009, weight_decay=0.005)
    trace = []
    for epoch in range(STEPS):
        opt.zero_grad()
        p = net(x[train])
        delta = p[:, 0] * 3 + 9 - target
        loss = (
            (1.0 + delta.square()).sqrt().mean()
            - 1
            + 0.65 * F.binary_cross_entropy_with_logits(p[:, 1], late)
        )
        if epoch in (0, 24, 49, 99, 149, STEPS - 1):
            trace.append([epoch, round(float(loss.detach()), 6)])
        loss.backward()
        opt.step()
    pred = net(x).detach()
    y = np.c_[9 + 3 * pred[:, 0].numpy(), torch.sigmoid(pred[:, 1]).numpy()].astype(
        float
    )
    # Conservative calibration. Two avoided collisions are required per
    # new collision induced by modifying an otherwise sufficient pulse.
    grid = []
    for v in np.arange(0, 101, 5):
        score = stats(t[cal], wait(y[cal], v / 100.0))
        grid.append([int(v), score["rescued"], score["harm"], score["delayed"]])
    # The full optimum may recommend delaying almost every request. Keep
    # at least 95% of projected net benefit and intervene as rarely as
    # possible. Time alone remains a separate, unfiltered comparison.
    peak = max(r[1] - 2 * r[2] for r in grid)
    eligible = [r for r in grid if 100 * (r[1] - 2 * r[2]) >= 95 * peak]
    cutoff = min(eligible, key=lambda r: (r[3], -r[0]))[0]
    weights = (
        torch.nn.utils.parameters_to_vector(net.parameters())
        .detach()
        .numpy()
        .astype("<f4")
    )
    assert len(weights) == (N + 1) * H + (H + 1) * 2
    blob = b"SVT1" + weights.tobytes()
    report = {
        "parameters": len(weights),
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "first": FIRST,
        "count": COUNT,
        "torch": torch.__version__,
        "optimizer": "ShiraStep",
        "seed": SEED,
        "updates": STEPS,
        "loss_before_update": trace,
        "calibration_pct_rescued_harm_delayed": grid,
        "cutoff_pct": cutoff,
        "splits": {},
    }
    for name, mask, (a, b) in zip(
        ("train", "calibration", "validation"), masks, SPLITS, strict=True
    ):
        errors = np.abs(y[mask, 0] - t[mask])
        report["splits"][name] = {
            "first": FIRST + a,
            "count": b - a,
            "covered_routes": len(np.unique(k[mask])),
            "mae_ticks": round(float(errors.mean()), 5),
            "p90_ticks": round(float(np.percentile(errors, 90)), 5),
            "within_one_tick": int((errors <= 1).sum()),
            "unmodified": stats(t[mask], 0),
            "time_only": stats(t[mask], wait(y[mask], 0)),
            "calibrated": stats(t[mask], wait(y[mask], cutoff / 100.0)),
        }
    return blob, report, y


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--predictions", type=Path)
    a = p.parse_args()
    if (
        a.weights.exists()
        or a.report.exists()
        or (a.predictions and a.predictions.exists())
    ):
        p.error("use new paths")
    blob, report, y = fit(read(a.csv))
    report["data_sha256"] = hashlib.sha256(a.csv.read_bytes()).hexdigest()
    with a.weights.open("xb") as f:
        f.write(blob)
    with a.report.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    if a.predictions:
        with a.predictions.open("xb") as f:
            np.savetxt(f, y, fmt="%.9g")
    print(report["cutoff_pct"], report["splits"]["validation"])


if __name__ == "__main__":
    main()
