"""Collect matched RGB pairs and train the Gates visual jump verifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn

from shira.optim import ShiraStep

ROOT = Path("integrations/course")
MODEL = Path("models/motion/recovery.bin")
REPORT = Path("reports/motion-recovery-dev.json")
DIM, HIDDEN, OUT = 135, 24, 4
THRESHOLD = 0.995


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(data):
    a = np.frombuffer(data, dtype="<f4").reshape(-1, 7 + DIM)
    if len(a) % 8 or not np.isfinite(a).all():
        raise ValueError("Matched finite groups required")
    twins = a.reshape(-1, 2, 4, 7 + DIM)
    if not (
        np.all(twins[:, :, :, :3] == twins[:, :1, :1, :3])
        and np.all(twins[:, :, :, 3] == np.array([[0], [1]]))
        and np.all(twins[:, :, :, 4] == twins[:, :1, :1, 4])
        and np.all(twins[:, :, :, 6] == np.arange(1, 5))
        and np.all(twins[:, 0, :, 5] > 0)
        and np.all(twins[:, 1, :, 5] == 0)
        and np.array_equal(np.unique(a[:, 0]), np.arange(21551, 21691))
    ):
        raise ValueError("Broken counterfactual set")
    train = a[:, 0] < 21651
    failed = a[:, 3]
    distance = a[:, 4]
    targets = np.stack([failed, distance <= 2, distance <= 1.35, distance <= 1], axis=1)
    # Do not include any labels, scene ID, true height, tick or stream type.
    return a[:, 7:], targets, train


def learn(x, y, train):
    torch.set_num_threads(1)
    torch.manual_seed(9001)
    mean = x[train].mean(0)
    inv = 1 / np.maximum(0.03, x[train].std(0))
    standardized = np.clip((x - mean) * inv, -5, 5).astype("f")
    batch = torch.tensor(standardized[train])
    target = torch.tensor(y[train]).float()
    net = nn.Sequential(
        nn.Linear(x.shape[1], HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, OUT)
    )
    opt = ShiraStep(net.parameters(), lr=0.012, weight_decay=0.004)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 800, eta_min=0.001)
    weights = torch.tensor([2.0, 0.4, 0.7, 0.7])
    for _ in range(800):
        ids = torch.randint(len(batch), (512,))
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(batch[ids]), target[ids], weight=weights
        )
        loss.backward()
        opt.step()
        lr.step()
    with torch.no_grad():
        result = net(torch.tensor(standardized)).sigmoid().numpy()
    values = [mean, inv, *[v.detach().numpy() for v in net.parameters()]]
    return b"RCV1" + b"".join(v.astype("<f4").tobytes() for v in values), result


def quality(scores, labels):
    failed = labels[:, 0] > 0
    close = labels[:, 1] > 0
    picked = scores[:, 0] > THRESHOLD
    return {
        "failed": int(failed.sum()),
        "executed": int((~failed).sum()),
        "detected": int((failed & picked).sum()),
        "false": int((~failed & picked).sum()),
        "max_false_score": round(float(scores[~failed, 0].max()), 6),
        "within_two_accuracy": round(float(np.mean((scores[:, 1] > 0.5) == close)), 6),
    }


def fit(binary: Path, work: Path):
    work.mkdir(exist_ok=False, parents=True)
    data = subprocess.check_output([binary, "collect"])
    x, y, train = read(data)
    result = {
        "format": "RCV1",
        "shape": [DIM, HIDDEN, OUT],
        "training_parameters": (DIM + 1) * HIDDEN + (HIDDEN + 1) * OUT,
        "seed": 9001,
        "updates": 800,
        "batch": 512,
        "scenes": {"train": [21551, 21650], "development": [21651, 21690]},
        "examples": {"train": int(train.sum()), "development": int((~train).sum())},
        "paired_preframes": len(x) // 8,
        "data_sha256": digest(data),
        "threshold": THRESHOLD,
        "candidates": {},
    }
    designs = {
        "color": np.arange(99),
        "color_flow": np.arange(DIM),
        "compressed_color": np.arange(44, 99),
        "flow_motion": np.arange(95, DIM),
    }
    for name, cols in designs.items():
        model, scores = learn(x[:, cols], y, train)
        result["candidates"][name] = quality(scores[~train], y[~train])
        if name == "color_flow":
            (work / "recovery.bin").write_bytes(model)
            result["bytes"] = len(model)
            result["weights_sha256"] = digest(model)
            # Check the actual deployment implementation, including normalization.
            # A new trial may differ from the published weights after retraining.
            if model == MODEL.read_bytes():
                raw = subprocess.check_output(
                    [binary, "parity"], input=x.astype("<f4").tobytes()
                )
                native = np.frombuffer(raw, "<f4").reshape(scores.shape)
                difference = float(np.max(np.abs(native - scores)))
                mismatches = int(
                    np.sum((native[:, 0] > THRESHOLD) != (scores[:, 0] > THRESHOLD))
                )
                if not difference < 3e-5 or mismatches:
                    raise ValueError("Inference changed", difference, mismatches)
                result["parity"] = {
                    "cases": len(x),
                    "max_abs": difference,
                    "mismatches": mismatches,
                }
    (work / "dev.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    fit(args.binary.resolve(), args.work)
