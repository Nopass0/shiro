"""Calibrated distribution over 12 W × jump × {left,still,right} combinations.

Only the frozen game controller feeds this module. No action history or
in-game coordinates enter the network, including during offline scoring.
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

from bench.react import BASE, history, labels, read, sha
from bench.react_vision import open_vision

LOOK = 3
COMBOS = 4 * LOOK
HEADS = 3 * COMBOS + 4
VIS = 208


def cats(bits):
    return (
        bits[..., 0].astype("i") * 6
        + bits[..., 1].astype("i") * 3
        + bits[..., 2].astype("i")
        + bits[..., 3].astype("i") * 2
    )


def table():
    c = np.arange(COMBOS, dtype=np.int32)
    return np.array([c // 6, c // 3 % 2, c % 3 == 1, c % 3 == 2], np.float32).T.copy()


def multi():
    w, j, l, r = table().T
    return np.array(
        [w, j, l, r, w * l, w * r, w * j * l, w * j * r], np.float32
    ).T.copy()


def features(vis, scores, rows, steps, method):
    a = vis[rows].astype("f")
    b = scores[rows].astype("f")
    if method == "now":
        return np.concatenate([a, b], -1)
    d = np.minimum(steps[rows], 1)
    previous = rows - d
    if method == "vision":
        return np.concatenate([a, b, a - vis[previous], b - scores[previous]], -1)
    if method == "simple":
        return np.concatenate([b, b - scores[previous]], -1)
    if method == "fast":
        return np.concatenate([a, b, a[:, 96:] - vis[previous, 96:]], -1)
    raise ValueError(method)


def network(n, hidden):
    return nn.Sequential(
        nn.Linear(n, hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, HEADS),
    )


def dataset(cache, part):
    scores, y, starts, meta = read(cache, part)
    vis = open_vision(cache, part, meta)
    return (vis, scores, history(len(scores), starts)), y, starts


def inputs(data, rows, method):
    return features(data[0], data[1], rows, data[2], method)


def fit(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    data, y, begins = dataset(args.cache, "train")
    truth = labels(y, begins)
    idx = cats(truth)
    transitions = (1 - truth[:, 0]) * truth[:, 1]
    del truth
    sample = inputs(data, rng.integers(0, len(y), 16384), args.method)
    mean = sample.mean(0, dtype=np.float64).astype("f")
    inv = np.reciprocal(np.maximum(0.012, sample.std(0, dtype=np.float64))).astype("f")
    del sample
    net = network(len(mean), args.width)
    from shira.optim import optimizer, state_bytes

    opt = optimizer(args.opt, net.parameters(), args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.steps, args.lr * 0.125
    )
    tic = time.monotonic()
    left = 0
    net.train()
    event_weight = torch.tensor([7.0, 12.0, 3.0, 3.0])
    total = 0.0
    for step in range(1, args.steps + 1):
        if left < args.batch:
            order = rng.permutation(len(y))
            left = len(order)
        rows = order[left - args.batch : left]
        left -= args.batch
        x = inputs(data, rows, args.method)
        t = torch.from_numpy(idx[rows].astype(np.int64))
        o = torch.from_numpy(transitions[rows])
        z = net(torch.from_numpy((x - mean) * inv).clamp_(-8, 8))
        ce = F.cross_entropy(
            z[:, : 3 * COMBOS].reshape(-1, COMBOS), t.reshape(-1), reduction="none"
        ).reshape(-1, 3)
        rest, now, future = ce.mean(0)
        opening = F.binary_cross_entropy_with_logits(
            z[:, 3 * COMBOS :], o, pos_weight=event_weight
        )
        loss = now + args.before * rest + args.lead * future + args.change * opening
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        schedule.step()
        total += loss.item()
        if step % 500 == 0 or step == args.steps:
            print(
                step,
                round(total / ((step - 1) % 500 + 1), 5),
                round(time.monotonic() - tic, 2),
                flush=True,
            )
            total = 0.0
    cfg = {k: v for k, v in vars(args).items() if k not in ("cache", "path")}
    cfg.update(
        base=sha(BASE),
        params=sum(p.numel() for p in net.parameters()),
        state=state_bytes(opt),
        dimensions=len(mean),
        event_weight=event_weight.tolist(),
    )
    weights = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    np.savez(
        args.path,
        mean=mean,
        inv=inv,
        config=np.frombuffer(json.dumps(cfg).encode(), np.uint8),
        **weights,
    )
    print(cfg, sha(args.path), flush=True)


def classify(path, data):
    with np.load(path, allow_pickle=False) as f:
        cfg = json.loads(f["config"].tobytes())
        if cfg["base"] != sha(BASE):
            raise ValueError("unrecognized encoder")
        net = network(cfg["dimensions"], cfg["width"])
        net.load_state_dict({k: torch.from_numpy(f[k]) for k in net.state_dict()})
        mean, inv = f["mean"], f["inv"]
    net.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(data[0]), 2048):
            rows = np.arange(start, min(len(data[0]), start + 2048))
            x = inputs(data, rows, cfg["method"])
            z = net(torch.from_numpy((x - mean) * inv).clamp_(-8, 8))
            first = (
                z[:, : 3 * COMBOS]
                .reshape(-1, 3, COMBOS)
                .softmax(-1)
                .flatten(start_dim=1)
            )
            onset = torch.sigmoid(
                z[:, 3 * COMBOS :] - torch.log(z.new_tensor(cfg["event_weight"]))
            )
            out.append(torch.cat([first, onset], 1).numpy())
    return np.concatenate(out), cfg


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--opt", choices=["shira", "adamw", "adafactor"], default="shira")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--steps", type=int, default=7200)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--before", type=float, default=0.45)
    p.add_argument("--lead", type=float, default=0.35)
    p.add_argument("--change", type=float, default=0.75)
    p.add_argument(
        "--method", choices=["vision", "fast", "simple", "now"], default="vision"
    )
    p.add_argument("--seed", type=int, default=703)
    return p.parse_args()


if __name__ == "__main__":
    fit(cli())
