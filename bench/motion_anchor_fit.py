"""Fit a read-only camera bookmark on original rendered wall panels."""

from __future__ import annotations

import argparse
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from bench.personal_timing_report import dump
from scripts.minecraft import compile_sources, java_cmd
from shira.optim import ShiraStep, state_bytes

SRC = Path("integrations/motion/anchor")
WEIGHTS = Path("models/motion/anchor.bin")
REPO = SRC.parents[2]
TRAIN = (1185000, 880, 40)
DEV = (1475000, 180, 40)
SEED = 293449
STEPS = 1100
BATCH = 256
DIM = 32
THRESHOLD = 0.94
MAGIC = b"SHA1"


def java(folder):
    inputs = [
        SRC / "Anchor.java",
        SRC / "Bookmark.java",
        SRC / "Studio.java",
        Path("bench/AnchorPairs.java"),
    ]
    compile_sources(inputs, folder, [])
    return java_cmd() + ["-cp", str(folder), "dev.shiro.motion.AnchorPairs"]


def parse(raw):
    z = np.frombuffer(raw, dtype=">f4").astype(np.float32).reshape(-1, 7 + DIM)
    if not np.isfinite(z).all():
        raise ValueError("Bad data")
    x, y, k, u, v, gate, confidence = z[:, :7].T
    err = np.hypot(x - u, y - v)
    reachable = ~np.isin(k, [5, 6, 7]) & (np.abs(x) <= 24) & (np.abs(y) <= 15)
    good = reachable & (err <= 1.75)
    return {
        "error": err,
        "reach": reachable,
        "good": good,
        "kind": k.astype(int),
        "gate": gate.astype(bool),
        "confidence": confidence,
        "x": z[:, 7:],
    }


def train(data):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    a = data["x"]
    t = data["good"].astype("f")
    mean = a.mean(0)
    inv = 1 / np.maximum(a.std(0), 0.01)
    inp = torch.from_numpy(np.clip((a - mean) * inv, -6, 6))
    target = torch.from_numpy(t[:, None])
    model = nn.Sequential(nn.Linear(DIM, 20), nn.Tanh(), nn.Linear(20, 1))
    loss = nn.BCEWithLogitsLoss()
    opt = ShiraStep(model.parameters(), lr=0.005, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0003)
    trace = []
    for i in range(STEPS):
        sample = torch.randint(len(t), (BATCH,))
        opt.zero_grad()
        val = loss(model(inp[sample]), target[sample])
        val.backward()
        opt.step()
        schedule.step()
        if i in (0, 99, 499, STEPS - 1):
            trace.append([i + 1, round(float(val.detach()), 7)])
    params = [mean, inv, *[p.detach().numpy() for p in model.parameters()]]
    weights = MAGIC + b"".join(v.astype(">f4").tobytes() for v in params)
    return weights, {
        "optimizer": "ShiraStep",
        "state_bytes": state_bytes(opt),
        "trace": trace,
        "train_count": len(a),
        "positive_count": int(t.sum()),
        "steps": STEPS,
        "seed": SEED,
        "batch": BATCH,
        "parameters": sum(p.numel() for p in model.parameters()),
        "inference_bytes": len(weights),
        "sha256": sha256(weights).hexdigest(),
    }


def stats(data):
    x, reach, good, gate, conf, kind = [
        data[k] for k in ["x", "reach", "good", "gate", "confidence", "kind"]
    ]
    methods = {
        "all": np.ones_like(good),
        "distinctive": gate,
        "low_error": gate & (x[:, 6] <= 4),
        "learned": gate & (conf >= THRESHOLD),
    }
    out = {"count": len(x), "reachable": int(reach.sum())}
    for n, m in methods.items():
        ok = int((m & good).sum())
        out[n] = {
            "accepted": int(m.sum()),
            "correct": ok,
            "precision": ok / max(1, int(m.sum())),
            "success": ok / max(1, out["reachable"]),
            "wrong": int((m & ~good).sum()),
            "outside": int((m & ~reach & ~np.isin(kind, [5, 6, 7])).sum()),
            "changed": int((m & (kind == 5)).sum()),
            "duplicate": int((m & (kind == 6)).sum()),
            "covered": int((m & (kind == 7)).sum()),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        cp = java(folder)
        raw = subprocess.check_output([*cp, "fit", *map(str, TRAIN)])
        weights, result = train(parse(raw))
        (folder / "shiro").mkdir()
        (folder / "shiro/anchor.bin").write_bytes(weights)
        dev = parse(subprocess.check_output([*cp, "dev", *map(str, DEV)]))
        out = {
            "training": TRAIN,
            "validation": DEV,
            "train": result,
            "dev": stats(dev),
            "description": "Synthetic pairs at 128x72. Correct if visible within 1.75 px. No real-world labels.",
        }
        dump(args.report, out)
        args.output.write_bytes(weights)


if __name__ == "__main__":
    main()
