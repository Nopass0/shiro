"""Small CPU imitation learner for the isolated virtual gates exercise only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bench.motion_course import sha
from shira.optim import ShiraStep

N, H1, H2, Y = 68, 48, 24, 4
SEED = 39511
COUNT = (N + 1) * H1 + (H1 + 1) * H2 + (H2 + 1) * Y
NET = Path("bench/CourseBrain.java")
COLLECTOR = Path("bench/CourseLearn.java")
WEIGHTS = Path("models/motion/course.bin")


def decode(path):
    a = np.fromfile(path, dtype=">f4").reshape(-1, N + Y).astype("f")
    if not np.isfinite(a).all() or not np.all((a[:, N + 3] == 0) | (a[:, N + 3] == 1)):
        raise ValueError("invalid annotation")
    return torch.from_numpy(a[:, :N]), torch.from_numpy(a[:, N:])


def encode(model):
    buf = b"CGR1" + b"".join(
        p.detach().numpy().astype(">f4").tobytes() for p in model.parameters()
    )
    if len(buf) != 4 + COUNT * 4:
        raise ValueError("parameter count")
    return buf


def fit(examples, destination, rounds, seed=SEED):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, y = map(torch.cat, zip(*(decode(p) for p in examples), strict=True))
    model = nn.Sequential(
        nn.Linear(N, H1), nn.ReLU(), nn.Linear(H1, H2), nn.ReLU(), nn.Linear(H2, Y)
    )
    optimizer = ShiraStep(model.parameters(), lr=0.0040, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, rounds, eta_min=0.00030
    )
    records = []
    weight = torch.tensor([2.0, 1.3, 0.8])
    jump_weight = torch.tensor(6.0)
    for i in range(rounds):
        batch = torch.randint(len(x), (384,))
        z = model(x[batch])
        labels = y[batch]
        error = ((z[:, :3] - labels[:, :3]).square() * weight).mean()
        leap = nn.functional.binary_cross_entropy_with_logits(
            z[:, 3], labels[:, 3], pos_weight=jump_weight
        )
        loss = error + 0.42 * leap
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if i in (0, rounds // 2, rounds - 1):
            records.append({"update": i + 1, "loss": round(float(loss.detach()), 7)})
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("training diverged")
    with destination.open("xb") as f:
        f.write(encode(model))
    info = {
        "observations": len(x),
        "jumps": int(y[:, 3].sum()),
        "rounds": rounds,
        "seed": seed,
        "parameters": COUNT,
        "model_sha256": sha(destination),
        "samples_sha256": [sha(p) for p in examples],
        "training": records,
    }
    print(json.dumps(info), flush=True)
    return info


def train(out, sdk, fetch):
    from tempfile import TemporaryDirectory

    from bench.motion_course import (
        SOURCE,
        compile_course,
        invoke,
        rows,
        summarize,
        write,
    )

    out.mkdir(parents=True)
    with TemporaryDirectory(dir=out) as directory:
        root = Path(directory)
        cp = compile_course(root, sdk, fetch, [NET, COLLECTOR])
        archive = []
        info = {
            "source": {
                str(p): sha(p)
                for p in (
                    SOURCE,
                    NET,
                    COLLECTOR,
                    Path(__file__).resolve().relative_to(Path.cwd()),
                    Path("shira/optim.py"),
                )
            },
            "engine": torch.__version__,
            "optimizer": "ShiraStep",
            "split": "development",
            "dev_starts": [1000, 1009],
            "rounds": [],
        }
        for phase, (start, n, updates) in enumerate(
            [(10000, 288, 1500), (10288, 180, 2300)]
        ):
            data = root / f"phase{phase}.bin"
            invoke(
                root,
                cp,
                "CourseLearn",
                "train",
                data,
                start,
                n,
                archive[-1] if phase else "-",
                phase,
                egl=True,
            )
            weights = out / f"phase{phase + 1}.bin"
            fitlog = fit(
                [root / f"phase{i}.bin" for i in range(phase + 1)], weights, updates
            )
            archive.append(weights)
            dev = root / f"dev{phase}"
            dev.mkdir()
            invoke(root, cp, "CourseLearn", "dev", dev, 1000, 10, weights, egl=True)
            result = summarize(dev, rows(dev, 1000, 10, ["gates"]))
            info["rounds"].append(
                {"new_seeds": [start, start + n - 1], "fit": fitlog, "dev": result}
            )
            print(
                "Development",
                phase + 1,
                {k: v["finishes"] for k, v in result["rollouts"]["gates"].items()},
                flush=True,
            )
        info["selected"] = 2
        info["selection"] = (
            "More completed runs at 10 Hz and variable sampling without reducing 20 Hz success."
        )
        write(out / "training.json", info)


def main():
    import argparse

    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--sdk", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--fetch", action="store_true")
    args = a.parse_args()
    train(args.out.resolve(), args.sdk.resolve(), args.fetch)


if __name__ == "__main__":
    main()
