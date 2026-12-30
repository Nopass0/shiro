"""Can an existing motor proposal be held for one, two or three extra ticks?"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bench.motion_eval import load
from bench.react_cache import BASE, ids
from scripts.vpt_stream import cache_path
from shira.motion import BINS, KEYS, MOTOR
from shira.optim import ShiraStep

TICKS = 160
N = 7 + BINS + 7 + 2
H = 24
OUTPUT = 12
SEED = 225180
CAP = 4096
UPDATES = 1100
HEADER = b"SHC1"


def encoded(z):
    """Only existing scores of the last RGB frame. No action labels."""
    if z.shape[-1] != MOTOR + 11 or not np.isfinite(z).all():
        raise ValueError("motion scores")
    x = np.concatenate(
        [
            z[..., :7] * 0.25,
            z[..., len(KEYS) + BINS : MOTOR] * 0.20,
            z[..., MOTOR : MOTOR + 7] * 0.25,
            z[..., -2:],
        ],
        -1,
    )
    return np.clip(x, -2.5, 2.5).astype("f")


def future(y):
    """For each tick, expiry targets at the following 50/100/150 ms."""
    if y.ndim != 3 or y.shape[-2:] != (TICKS, 11) or not np.isfinite(y).all():
        raise ValueError("invalid action clip")
    flags = np.stack(
        [y[..., 0] > 0.5, y[..., 4] > 0.5, y[..., 10] <= -0.75, y[..., 10] >= 0.75],
        axis=-1,
    )
    size = TICKS - 3
    return np.concatenate([flags[:, h : h + size] for h in (1, 2, 3)], -1).astype("f")


def chunks(root, net):
    for episode, row in ids("train"):
        if row["part"] != "train" or row["fold"] != "train":
            raise ValueError("not a training episode")
        with np.load(cache_path(root, episode), allow_pickle=False) as data:
            if json.loads(data["meta"].tobytes()) != row:
                raise ValueError("unmatched training episode")
            n = row["count"] // TICKS
            if not n:
                continue
            count = n * TICKS
            x = data["x"][:count].reshape(n, TICKS, 244).astype("f")
            y = data["y"][:count].reshape(n, TICKS, 11).astype("f")
        x[:, 0, :240].reshape(n, 24, 10)[:, :, 5:] = 0
        x[:, 0, 240:] = 0
        with torch.inference_mode():
            z = net(torch.from_numpy(x))[0].numpy()
        # A fresh policy always starts neutral. Omit targets crossing a reset.
        yield (
            episode,
            n,
            encoded(z[:, 1:-3]).reshape(-1, N),
            future(y)[:, 1:].reshape(-1, OUTPUT),
        )


def observations(root):
    records = []
    h = hashlib.sha256()
    counts = {}
    net = load(BASE)
    for episode, n, x, y in chunks(root, net):
        h.update(episode.encode())
        h.update(x.tobytes())
        h.update(y.tobytes())
        counts[episode] = n
        records.append((x, y))
        if len(records) % 40 == 0:
            print(len(records), "episodes read", flush=True)
    a, b = [np.concatenate(q) for q in zip(*records, strict=True)]
    return (
        a,
        b,
        {
            "episodes": len(counts),
            "windows": sum(counts.values()),
            "samples": len(a),
            "feature_digest": h.hexdigest(),
        },
    )


def fit(x, y):
    torch.manual_seed(SEED)
    net = nn.Sequential(nn.Linear(N, H), nn.Tanh(), nn.Linear(H, OUTPUT))
    opt = ShiraStep(net.parameters(), lr=0.005, weight_decay=0.005)
    steps = torch.optim.lr_scheduler.CosineAnnealingLR(opt, UPDATES, eta_min=0.0005)
    inputs = torch.from_numpy(x)
    target = torch.from_numpy(y)
    trace = []
    for step in range(UPDATES):
        rows = torch.randint(len(x), (CAP,))
        opt.zero_grad()
        logits = net(inputs[rows])
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target[rows])
        if step in (0, 49, 149, 349, 699, UPDATES - 1):
            trace.append([step, round(float(loss.detach()), 7)])
        loss.backward()
        opt.step()
        steps.step()
    flat = torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy()
    if len(flat) != (N + 1) * H + (H + 1) * OUTPUT:
        raise ValueError("network shape")
    return HEADER + flat.astype(">f4").tobytes(), trace


def load_head(blob):
    if blob[:4] != HEADER or len(blob) != 4 + 4 * ((N + 1) * H + (H + 1) * OUTPUT):
        raise ValueError("weights")
    flat = np.frombuffer(blob[4:], dtype=">f").astype("f")
    if not np.isfinite(flat).all() or np.abs(flat).max() > 32:
        raise ValueError("invalid weights")
    w, bias, v, offset = np.split(flat, [H * N, H * (N + 1), H * (N + 1 + OUTPUT)])

    def predict(x):
        raw = np.tanh(x @ w.reshape(H, N).T + bias) @ v.reshape(OUTPUT, H).T + offset
        return (1 / (1 + np.exp(-raw))).reshape(-1, 3, 4)

    return predict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    if a.weights.exists() or a.report.exists():
        p.error("use new output paths")
    torch.set_num_threads(1)
    x, y, info = observations(a.cache)
    blob, trace = fit(x, y)
    p = load_head(blob)(x[::1000])
    if not np.isfinite(p).all():
        raise ValueError("invalid export")
    info.update(
        {
            "torch": torch.__version__,
            "seed": SEED,
            "encoder": hashlib.sha256(BASE.read_bytes()).hexdigest(),
            "steps": UPDATES,
            "batch": CAP,
            "parameters": len(blob) // 4 - 1,
            "bytes": len(blob),
            "optimizer": "ShiraStep",
            "training_minibatch_loss": trace,
            "sha256": hashlib.sha256(blob).hexdigest(),
        }
    )
    with a.weights.open("xb") as f:
        f.write(blob)
    with a.report.open("x") as f:
        f.write(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
