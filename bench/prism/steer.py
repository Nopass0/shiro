"""Distil alternative trajectories into a 148-input policy using a single CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bench.motion_course import sha
from shira.optim import ShiraStep

INPUTS, WIDTH, NECK, ACTIONS = 148, 48, 24, 8
SEED = 22_045
COUNTS = (INPUTS + 1) * WIDTH + (WIDTH + 1) * NECK + (NECK + 1) * ACTIONS
MAGIC = b"PRC1"


def batch(path: Path):
    a = np.fromfile(path, dtype="<f4")
    if not a.size or a.size % (INPUTS + ACTIONS) or not np.isfinite(a).all():
        raise ValueError("invalid training records")
    x = torch.from_numpy(a.reshape(-1, INPUTS + ACTIONS))
    feats, scores = x[:, :INPUTS], x[:, INPUTS:]
    if not ((feats[:, 73] == 1).all() and (feats[:, 74] <= 0.25).all()):
        raise ValueError("not a gap of four with sparse history")
    no_side = feats[:, 71] == 0
    if not torch.equal(scores[no_side, ::2], scores[no_side, 1::2]):
        raise ValueError("inconsistent duplicate controls")
    return feats, scores


def blob(model):
    weights = [v.detach().numpy().astype(">f4").tobytes() for v in model.parameters()]
    raw = MAGIC + b"".join(weights)
    if (
        len(raw) != 4 + 4 * COUNTS
        or not np.isfinite(np.frombuffer(raw[4:], dtype=">f4")).all()
    ):
        raise ValueError("invalid model")
    return raw


def fit(path: Path, out: Path, steps=1400):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    x, scores = batch(path)
    net = nn.Sequential(
        nn.Linear(INPUTS, WIDTH),
        nn.ReLU(),
        nn.Linear(WIDTH, NECK),
        nn.ReLU(),
        nn.Linear(NECK, ACTIONS),
    )
    opt = ShiraStep(net.parameters(), lr=0.0035, weight_decay=0.0008)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00018)
    maximum = scores.amax(dim=-1, keepdim=True)
    regret = maximum - scores
    # A near-tie should not turn into a hard training target. Protect against
    # outlier branches that catch a corner, without discarding those frames.
    target = torch.log1p(regret / 0.035)
    target = target.mean(-1, keepdim=True) - target
    data = []
    for i in range(steps):
        rows = torch.randint(len(x), (256,))
        y = net(x[rows])
        err = nn.functional.smooth_l1_loss(y, target[rows], beta=0.4)
        loss = err + 0.25 * nn.functional.cross_entropy(y, target[rows].softmax(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if i in {0, steps // 2, steps - 1}:
            with torch.inference_mode():
                ids = net(x).argmax(-1, keepdim=True)
                data.append(
                    {
                        "step": i + 1,
                        "loss": float(loss.detach()),
                        "regret": float(regret.gather(1, ids).mean()),
                    }
                )
    with out.open("xb") as f:
        f.write(blob(net))
    return {
        "seed": SEED,
        "updates": steps,
        "count": len(x),
        "parameters": COUNTS,
        "torch": torch.__version__,
        "examples": sha(path),
        "model": sha(out),
        "bytes": out.stat().st_size,
        "reference_regret": float(regret[:, 1].mean()),
        "training": data,
    }


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("examples", type=Path)
    arg.add_argument("model", type=Path)
    args = arg.parse_args()
    stats = fit(args.examples, args.model)
    with args.model.with_suffix(".json").open("x", encoding="utf8") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")
    print(stats)


if __name__ == "__main__":
    main()
