"""Train a causal sparse-update gate policy in the isolated 3D simulator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from bench import motion_course as engine
from bench import motion_still_course as guards
from shira.optim import ShiraStep

INPUT, FIRST, SECOND, HEAD = 88, 56, 24, 3
COUNT = (INPUT + 1) * FIRST + (FIRST + 1) * SECOND + (SECOND + 1) * HEAD
SEED = 580107
CODE = Path("bench/Stride.java")
TEACHER = Path("bench/StrideCoach.java")
WEIGHTS = Path("models/motion/stride.bin")
REPORT = Path("reports/motion-stride-fit.json")


def network():
    return nn.Sequential(
        nn.Linear(INPUT, FIRST),
        nn.ReLU(),
        nn.Linear(FIRST, SECOND),
        nn.ReLU(),
        nn.Linear(SECOND, HEAD),
    )


def decode(path):
    examples = np.fromfile(path, dtype=">f4").reshape(-1, INPUT + HEAD).astype("f")
    x, y = examples[:, :INPUT], examples[:, INPUT:]
    if len(x) == 0 or not np.isfinite(examples).all() or np.any(abs(y) > 1):
        raise ValueError("invalid demonstration")
    if (
        not np.isin(y[:, 1], [-1, 0, 1]).all()
        or not np.isin(y[:, 2], [0, 1]).all()
        or not np.isin(x[:, 81], [0, 1]).all()
        or (y[:, 2] > x[:, 81]).any()
        or (x[:, 83] >= 7 / 8).any()
    ):
        raise ValueError("illegal sparse action")
    return torch.from_numpy(x), torch.from_numpy(y)


def encode(net):
    data = b"STR1" + b"".join(
        p.detach().numpy().astype(">f4").tobytes() for p in net.parameters()
    )
    if len(data) != 4 + 4 * COUNT:
        raise ValueError("size")
    return data


def fit(parts, output, updates, seed=SEED):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, y = map(torch.cat, zip(*(decode(p) for p in parts), strict=True))
    policy = network()
    opt = ShiraStep(policy.parameters(), lr=0.004, weight_decay=0.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=0.00023)
    checkpoints = []
    for i in range(updates):
        ids = torch.randint(len(y), (384,))
        h = x[ids]
        pred = policy(h)
        target = y[ids]
        turn = (pred[:, 0] - target[:, 0]).square().mean()
        lateral = (
            (pred[:, 1] - target[:, 1]).square() * (1 + 2 * target[:, 1].abs())
        ).mean()
        jump = nn.functional.binary_cross_entropy_with_logits(
            pred[:, 2], target[:, 2], reduction="none"
        )
        leap = (jump * h[:, 81]).mean()
        loss = 3 * turn + 0.6 * lateral + 0.5 * leap
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if i in (0, updates // 2, updates - 1):
            checkpoints.append([i + 1, round(float(loss.detach()), 7)])
    if not all(
        torch.isfinite(p).all() and (p.abs() <= 50).all() for p in policy.parameters()
    ):
        raise ArithmeticError("divergence")
    with output.open("xb") as out:
        out.write(encode(policy))
    result = {
        "sha256": engine.sha(output),
        "samples": len(x),
        "datasets": [engine.sha(p) for p in parts],
        "eligible": int(x[:, 81].sum()),
        "requested": int(y[:, 2].sum()),
        "lateral": int(y[:, 1].abs().sum()),
        "updates": updates,
        "snapshots": checkpoints,
        "seed": seed,
    }
    print(json.dumps(result), flush=True)
    return result


def train(folder, sdk):
    folder.mkdir(parents=True)
    with TemporaryDirectory(dir=folder) as scratch:
        root = Path(scratch)
        cp = engine.compile_course(root, sdk, False, [*guards.CODE, CODE, TEACHER])
        datasets = []
        phases = []
        previous = "-"
        for i, (first, num, updates) in enumerate(
            ((16000, 384, 1700), (16384, 256, 2600))
        ):
            data = root / f"data{i}.bin"
            dest = folder / f"stage{i + 1}.bin"
            engine.invoke(
                root,
                cp,
                "StrideCoach",
                data.resolve(),
                guards.WEIGHTS.resolve(),
                previous,
                first,
                num,
            )
            datasets.append(data)
            phases.append(
                {"start": first, "count": num, **fit(datasets, dest, updates)}
            )
            previous = dest.resolve()
        provenance = [
            engine.SOURCE,
            *guards.CODE,
            CODE,
            TEACHER,
            Path("bench/motion_stride_fit.py"),
            Path("shira/optim.py"),
            guards.WEIGHTS,
        ]
        info = {
            "inputs": {str(f): guards.sha(f) for f in provenance},
            "optimizer": "ShiraStep",
            "pytorch": torch.__version__,
            "parameters": COUNT,
            "bytes": 4 + 4 * COUNT,
            "phases": phases,
        }
        engine.write(folder / "report.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    train(args.work, args.sdk)
