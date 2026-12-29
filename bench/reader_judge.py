"""Estimate when a top short answer has sufficient support in the document.

Train with both complete indexes and training-only leave-one-out rivals. No raw
source, string IDs, target offsets, or answers go into the learned parameters.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bench.reader import digest, load
from bench.reader_values_report import exact
from shira.optim import optimizer, state_bytes

D = 56
H = 8
ROOT = Path("runs/reader/guard")
DRIVER = Path("runs/reader/judge")


def run_rows(source, dest, driver):
    dest.mkdir(parents=True, exist_ok=True)
    for filename in ("lines.txt", "queries.tsv"):
        shutil.copyfile(source / filename, dest / filename)
    subprocess.run([driver, dest], check=True)


def read(root, records):
    rows = np.fromfile(root / "proposals.f32", "<f4").reshape(-1, D + 5)
    keys = root.joinpath("queries.tsv").read_text(encoding="utf8").splitlines()
    lines = root.joinpath("lines.txt").read_bytes().splitlines()
    marks = []
    for i, j, masked, a, b in rows[:, :5].astype(int):
        pos, q = keys[i].split("\t")
        sample = records[i]
        assert q == sample["question"] and lines[int(pos)].decode() == sample["context"]
        assert 0 <= a < b <= len(lines[j]) and (not masked or int(pos) != j)
        truth = exact(lines[j][a:b].decode(), sample["answers"]["text"])
        marks.append(int(pos) == j and truth)
    x = torch.from_numpy(rows[:, 5:].copy())
    assert torch.isfinite(x).all()
    return x, torch.tensor(marks, dtype=torch.float32), rows[:, 2].astype(bool)


def score(y, mask, yes):
    hit = int((yes & y).sum())
    wrong = int((yes & ~y & ~mask).sum())
    absent = int((yes & mask).sum())
    return {
        "correct": hit,
        "wrong": wrong,
        "missing_target_wrong": absent,
        "merit": hit - 3 * wrong - 2 * absent,
    }


def encode(net):
    return (
        np.concatenate([p.detach().numpy().ravel() for p in net.parameters()])
        .astype("<f4")
        .tobytes()
    )


def train(name, seed, train, dev):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(D, H), nn.Tanh(), nn.Linear(H, 1))
    opt = optimizer(name, model.parameters(), 0.006)
    x, y, _ = train
    xu, yu, mask = dev
    goal = yu.numpy().astype(bool)
    retained = None
    rank = None
    for e in range(65):
        model.train()
        for group in torch.randperm(len(x)).split(96):
            z = model(x[group]).ravel()
            loss = F.binary_cross_entropy_with_logits(z, y[group])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            scores = model(xu).ravel().sigmoid().numpy()
        for cut in range(56, 99, 2):
            d = score(goal, mask, scores >= cut / 100)
            key = (d["merit"], -d["wrong"], -d["missing_target_wrong"], -e)
            if rank is None or key > rank:
                rank = key
                retained = (
                    encode(model),
                    {
                        "optimizer": name,
                        "seed": seed,
                        "epoch": e + 1,
                        "cut": cut / 100,
                        "dev": d,
                        "state_bytes": state_bytes(opt),
                    },
                )
    return rank, retained


def run(base, prepare, driver):
    a, b, _ = load()
    if prepare:
        for name in ("fit", "dev"):
            run_rows(Path("runs/reader/k6") / name, base / name, driver)
    train_data, dev = (read(base / x, d) for x, d in (("fit", a), ("dev", b)))
    y = dev[1].numpy().astype(bool)
    mask = dev[2]
    before = score(y, mask, np.ones_like(y))
    variants = [
        train(o, seed, train_data, dev)
        for seed in (366731, 15801)
        for o in ("shira", "adamw")
    ]
    _, (blob, winner) = max(variants, key=lambda x: x[0])
    path = base / "reader-judge.bin"
    path.write_bytes(blob)
    summary = {
        "n_fit": len(train_data[0]),
        "n_dev": len(dev[0]),
        "positive_fit": int(train_data[1].sum()),
        "missing_fit": int(train_data[2].sum()),
        "missing_dev": int(dev[2].sum()),
        "before": before,
        "models": [m for _, (_, m) in variants],
        "winner": winner,
        "digest": digest(path),
    }
    (base / "judge.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(before)
    for m in summary["models"]:
        print(m)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=ROOT)
    p.add_argument("--driver", type=Path, default=DRIVER)
    p.add_argument("--prepare", action="store_true")
    run(**vars(p.parse_args()))
