"""Estimate action changes from the present and past only.

The encoder is frozen. Every hidden output is a function of its own episode.
Previous, current and future button states provide *training targets only*.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bench.motion_early import events
from bench.react_cache import BASE, CONFIG, DIMS, read, sha
from shira.motion import decode

DECISION = json.loads(CONFIG.read_text())["decision"]
LAGS = (0, 1, 4)


def history(n, begins, lag=4):
    """Max episode-local offset at index t. No rolling across a reset."""
    length = np.minimum(np.arange(n), lag).astype(np.int32)
    for i in begins:
        end = min(n, i + lag)
        length[i:end] = np.arange(end - i)
    return length


def features(x, hist, slots):
    # x is a memmap or array. All differences are taken in float32.
    a = x[slots].astype("f")
    d = hist[slots]
    return np.concatenate([a] + [a - x[slots - np.minimum(d, k)] for k in LAGS[1:]], -1)


def labels(y, begins):
    g = events(y, y[:, 9:]).astype(np.float32)
    past = g.copy()
    past[1:] = g[:-1]
    past[begins] = g[begins]
    future = g.copy()
    future[:-1] = g[1:]
    end = np.array(begins[1:] + [len(y)]) - 1
    future[end] = g[end]
    return np.stack([past, g, future], 1)


def model(hidden):
    return nn.Sequential(
        nn.Linear(len(LAGS) * DIMS, hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, 5 * 4),
    )


def loss(z, t, slope, focus):
    u, up, enter, leave, ahead = z.reshape(-1, 5, 4).unbind(1)
    b, y, n = t.unbind(1)
    # Factor a proper joint distribution for (b,y).
    # up estimates the state at t-1 using observations up to t.
    bce = lambda a, v: F.softplus(a) - a * v
    h = (1 - b) * bce(enter, y) + b * bce(leave, 1 - y)
    prev = bce(up, b)
    changed = (b - y).abs()
    # Direct and lookahead heads stop the representation collapsing to a
    # detector for the previous state. Focus weights are optional ablations.
    lead = bce(ahead, n)
    return (
        (1 + focus * changed) * (bce(u, y) + slope * (prev + h)) + 0.34 * lead
    ).mean()


def fit(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    x, y, begins, _ = read(a.cache, "train")
    target = labels(y, begins)
    hist = history(len(x), begins)
    sample = features(x, hist, rng.integers(0, len(x), 65536))
    mu = sample.mean(0, dtype=np.float64).astype("f")
    sigma = np.maximum(sample.std(0, dtype=np.float64), 0.01).astype("f")
    del sample
    net = model(a.width)
    if a.optimizer == "shira":
        from shira.optim import ShiraStep

        opt = ShiraStep(net.parameters(), lr=a.lr)
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, a.lr / 10)
    tic = time.monotonic()
    total = 0
    # Shuffle individual examples again at every epoch.
    epoch = 0
    remain = 0
    net.train()
    for i in range(1, a.steps + 1):
        if remain < a.batch:
            order = rng.permutation(len(x))
            epoch += 1
            remain = len(x)
        slots = order[remain - a.batch : remain]
        remain -= a.batch
        inputs = torch.from_numpy((features(x, hist, slots) - mu) / sigma).clamp_(-8, 8)
        result = loss(net(inputs), torch.from_numpy(target[slots]), a.slope, a.focus)
        opt.zero_grad(set_to_none=True)
        result.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        scheduler.step()
        total += result.item()
        if i % 500 == 0 or i == a.steps:
            print(
                i,
                epoch,
                round(total / ((i - 1) % 500 + 1), 5),
                round(time.monotonic() - tic, 2),
                flush=True,
            )
            total = 0
    path = a.weights
    path.parent.mkdir(exist_ok=True, parents=True)
    config = {
        "base": sha(BASE),
        "steps": a.steps,
        "batch": a.batch,
        "width": a.width,
        "lr": a.lr,
        "seed": a.seed,
        "focus": a.focus,
        "slope": a.slope,
        "optimizer": a.optimizer,
        "lags": LAGS,
        "parameters": sum(v.numel() for v in net.parameters()),
    }
    np.savez(
        path,
        **{k: v.detach().numpy() for k, v in net.state_dict().items()},
        mu=mu,
        sigma=sigma,
        config=np.frombuffer(json.dumps(config).encode(), np.uint8),
    )
    print(config, sha(path), flush=True)


def predict(x, begins, path):
    with np.load(path, allow_pickle=False) as state:
        cfg = json.loads(state["config"].tobytes())
        assert cfg["base"] == sha(BASE) and cfg["lags"] == list(LAGS)
        net = model(cfg["width"])
        net.load_state_dict({k: torch.from_numpy(state[k]) for k in net.state_dict()})
        mean, scale = state["mu"], state["sigma"]
    hist = history(len(x), begins)
    net.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(x), 4096):
            slots = np.arange(start, min(start + 4096, len(x)))
            v = torch.from_numpy((features(x, hist, slots) - mean) / scale).clamp_(
                -8, 8
            )
            out.append(net(v).sigmoid().numpy().reshape(-1, 5, 4))
    return np.concatenate(out), cfg


def factors(out):
    direct, prev, enter, leave, ahead = out.transpose(1, 0, 2)
    onset = (1 - prev) * enter
    offset = prev * leave
    current = (prev + onset) - offset
    return direct, current, ahead, onset, offset


def base(x):
    key, mouse, *_ = decode(x[:, :50].astype("f"))
    return key, mouse


def summary(measure):
    return {
        k: np.round(np.mean(v), 5).item()
        for k, v in measure.items()
        if k in ("movement", "w", "jump", "yaw", "triple", "idle", "score", "objective")
    } | {
        "exact": round(np.mean(measure["rising"][0]).item(), 5),
        "near": round(np.mean(measure["rising"][1]).item(), 5),
    }


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=0.004)
    p.add_argument("--seed", type=int, default=302)
    p.add_argument("--slope", type=float, default=0.8)
    p.add_argument("--focus", type=float, default=0.0)
    p.add_argument("--optimizer", choices=["shira", "adamw"], default="adamw")
    return p.parse_args()


if __name__ == "__main__":
    fit(parse())
