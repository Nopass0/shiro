"""Fit bounded lateral + yaw predictions from prior RGB and action history, on CPU."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bench.motion_course import sha
from shira.optim import ShiraStep

DEPTH = 4
N, A, B, Y = 72 + DEPTH * 24, 48, 24, 2
SIZE = (N + 1) * A + (A + 1) * B + (B + 1) * Y
SEED = 831041


def read(file: Path):
    raw = np.fromfile(file, dtype=">f4")
    if not raw.size or raw.size % (N + Y) or not np.isfinite(raw).all():
        raise ValueError("Bad episodes")
    a = raw.reshape((-1, N + Y)).astype(np.float32)
    if np.abs(a[:, -2]).max() > 1.0 or not set(np.unique(a[:, -1])).issubset(
        {-1, 0, 1}
    ):
        raise ValueError("Invalid steering label")
    return torch.from_numpy(a)


def encode(model):
    return b"SPM1" + b"".join(
        p.detach().numpy().astype(">f4").tobytes() for p in model.parameters()
    )


def train(files, out, updates=1600):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    data = torch.cat([read(p) for p in files])
    x, y = data[:, :N], data[:, N:]
    model = nn.Sequential(
        nn.Linear(N, A), nn.ReLU(), nn.Linear(A, B), nn.ReLU(), nn.Linear(B, Y)
    )
    optimizer = ShiraStep(model.parameters(), lr=0.0035, weight_decay=0.0008)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, updates, eta_min=0.00018
    )
    records = []
    for t in range(updates):
        idx = torch.randint(len(x), (256,))
        pred = model(x[idx])
        angle, side = (pred - y[idx]).unbind(-1)
        loss = (angle.square() + 0.56 * side.square()).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if t in {0, updates // 2, updates - 1}:
            with torch.no_grad():
                result = model(x)
                misses = (
                    (result[:, 1].abs() > 0.48) * result[:, 1].sign() != y[:, 1]
                ).float()
                records.append(
                    {
                        "update": t + 1,
                        "mae_deg": round(
                            float(10 * (result[:, 0] - y[:, 0]).abs().mean()), 6
                        ),
                        "side_error": round(float(misses.mean()), 6),
                    }
                )
    blob = encode(model)
    if (
        len(blob) != 4 + SIZE * 4
        or not np.isfinite(np.frombuffer(blob[4:], dtype=">f4")).all()
    ):
        raise ValueError("Rejected adapter")
    with out.open("xb") as f:
        f.write(blob)
    return {
        "torch": torch.__version__,
        "examples": len(x),
        "seed": SEED,
        "updates": updates,
        "inputs": [sha(p) for p in files],
        "weights": sha(out),
        "parameters": SIZE,
        "bytes": len(blob),
        "training": records,
    }


def write_record(files, out):
    report = train([root / "train.f32" for root in files], out)
    out.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    return report
