"""Fit a causal jump correction against a cooldown-aware imitation objective.

All observed angles and key probabilities originate inside the frozen visual
network. Future opportunities are teacher targets only, on the training split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bench import motion_impulse_cache as data
from bench import motion_pulse_fit as pulse
from shira.optim import ShiraStep, state_bytes

N = pulse.TICKS
WAIT = 9
INPUT = pulse.IN + pulse.OUT + 2
HIDDEN = 24
OUTPUT = 6
STEPS = 1300
SEED = 126301
FROZEN = pulse.WEIGHTS
BASE = FROZEN.read_bytes()
HEADER = b"SHI1"


def guard(jump, stable):
    """Replicate Trial.commit on ordered requests. Ground comes from the executor."""
    requested = np.asarray(jump, bool)
    support = np.asarray(stable, bool)
    if (
        requested.shape[-1] != N
        or np.broadcast_shapes(requested.shape, support.shape) != requested.shape
    ):
        raise ValueError("Window length or alignment")
    support = np.broadcast_to(support, requested.shape)
    out = np.empty_like(requested)
    held = np.zeros_like(out[..., 0])
    last = np.zeros_like(held, dtype=np.int16)
    for t in range(N):
        press = requested[..., t]
        start = press & ~held & (t + 1 - last >= WAIT) & support[..., t]
        held = start | (held & press)
        out[..., t] = held
        last = np.where(start, t + 1, last)
    return out


def context(z):
    """Fresh proposals, frozen Pulse scores, and a bounded causal input."""
    values, cutoff = pulse.decode(BASE)
    x, rare, keys, turn = pulse.implementation(z)
    a, b, w, c, u, d = values
    scores = np.zeros((*rare.shape, pulse.OUT), dtype="f")
    h = np.tanh(np.clip((x[rare] - a) * b, -6, 6) @ w.T + c)
    scores[rare] = 1 / (1 + np.exp(-(h @ u.T + d)))
    before, _ = pulse.decisions((rare, keys, turn, scores), cutoff)
    walk = before[..., 0] > 0
    can = rare & ((keys[..., 4] > 0) | (walk & (turn != 0)))
    can[..., : WAIT - 1] = False
    aux = np.stack((walk, before[..., 4]), axis=-1)
    inp = np.concatenate([x[can], scores[can], aux[can]], axis=1)
    return keys, turn, before, can, inp


def choice(reward, exposed):
    """Optimal separated impulses on a known training sequence, one slot per impulse."""
    if reward.shape != exposed.shape or reward.shape[-1] != N:
        raise ValueError("Reward length")
    value = np.zeros((*reward.shape[:-1], N + WAIT), dtype=np.float32)
    score = np.zeros_like(reward, dtype=np.float32)
    for t in range(N - 1, -1, -1):
        idle = value[..., t + 1]
        execute = reward[..., t] + value[..., t + WAIT]
        score[..., t] = execute - idle
        value[..., t] = np.where(exposed[..., t], np.maximum(idle, execute), idle)
    return score, value[..., 0]


def teacher(keys, side, direction, candidate):
    """Broadcast the training labels, preserving the time and window axes."""
    leap = np.broadcast_to(keys[..., 4], direction.shape)
    forward = np.broadcast_to(keys[..., 0], direction.shape)
    turning = np.broadcast_to(side, direction.shape)
    triple = leap * forward * ((direction == turning) & (direction != 0))
    idle = (leap == 0) & (forward == 0) & (turning == 0)
    edge = np.zeros_like(leap)
    edge[..., 1:] = leap[..., 1:] * (1 - leap[..., :-1])
    # A separate head predicts an imminent start from the current RGB.
    soon = edge.copy()
    for lag, decay in ((1, 0.85), (2, 0.55), (3, 0.25)):
        np.maximum(soon[..., :-lag], decay * edge[..., lag:], out=soon[..., :-lag])
    reward = leap + 2 * triple + 0.5 * soon - 0.20 - 0.35 * idle
    margin, _ = choice(reward, candidate)
    return np.stack([leap, triple, soon, idle, margin > 0, margin / 4], axis=-1)[
        candidate
    ].astype("f")


def training(root):
    inputs, labels, dense = [], [], []
    windows = 0
    for row in data.cache.known("train"):
        # Use the base loader so that support is never read during fitting.
        z, y = data.cache.load(root, row)
        windows += len(z)
        _, turn, _, can, x = context(z[:, 1:4])
        inputs.append(x)
        labels.append(teacher(y[:, None], pulse.sign(y[:, None, :, -1]), turn, can))
        dense.append(
            teacher(
                pulse.bits(z["fresh"][:, :1]),
                pulse.sign(z["camera"][:, :1, :, 1].astype("f")),
                turn,
                can,
            )
        )
    joined = tuple(np.concatenate(group) for group in (inputs, labels, dense))
    x, human, _ = joined
    summary = {
        "episodes": len(inputs),
        "windows": windows,
        "ticks": windows * N,
        "opportunities": len(x),
        "joint": int(human[:, 1].sum()),
        "preferred": int(human[:, 4].sum()),
        "training_sha256": data.cache.sha(b"".join(a.tobytes() for a in joined)),
    }
    return joined, summary


def fit(samples, weight):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    x, human, dense = samples
    if (
        x.shape != (len(human), INPUT)
        or dense.shape != human.shape
        or human.shape[1] != OUTPUT
    ):
        raise ValueError("Bad feature or target dimension")
    mean = x.mean(axis=0)
    inv = 1 / np.maximum(0.1, x.std(axis=0))
    batch = torch.from_numpy(np.clip((x - mean) * inv, -6, 6))
    target = torch.from_numpy(human + weight * (dense - human))
    net = nn.Sequential(nn.Linear(INPUT, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, OUTPUT))
    opt = ShiraStep(net.parameters(), lr=0.005, weight_decay=0.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0005)
    log = []
    for i in range(STEPS):
        ix = torch.randint(len(batch), (512,))
        y = target[ix]
        opt.zero_grad()
        out = net(batch[ix])
        loss = nn.functional.binary_cross_entropy_with_logits(out[:, :5], y[:, :5])
        loss = loss + 0.5 * nn.functional.mse_loss(out[:, 5], y[:, 5])
        if i in (0, 50, 150, 400, 800, STEPS - 1):
            log.append([i, round(float(loss.detach()), 7)])
        loss.backward()
        opt.step()
        lr.step()
    params = [value.detach().numpy().copy() for value in net.parameters()]
    return [mean, inv, *params], {
        "seed": SEED,
        "weight": weight,
        "steps": STEPS,
        "loss": log,
        "parameters": sum(int(a.size) for a in params),
        "optimizer_bytes": state_bytes(opt),
    }


def predict(x, values):
    mean, inv, a, b, c, d = values
    h = np.tanh(np.clip((x - mean) * inv, -6, 6) @ a.T + b)
    out = h @ c.T + d
    out[:, :5] = 1 / (1 + np.exp(-out[:, :5]))
    return out


def learn(root, target):
    target.mkdir(parents=True, exist_ok=False)
    samples, summary = training(root)
    print(summary, flush=True)
    runs = []
    for i, weight in enumerate((0.0, 0.35, 0.70, 1.0)):
        params, stats = fit(samples, weight)
        with (target / f"trial-{i}.npz").open("xb") as f:
            np.savez(f, *params)
        stats["sha256"] = data.cache.sha(b"".join(a.tobytes() for a in params))
        print(i, stats["sha256"], stats["loss"][-1], flush=True)
        runs.append(stats)
    with (target / "fit.json").open("x") as f:
        json.dump({**summary, "runs": runs}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    learn(args.cache, args.destination)
