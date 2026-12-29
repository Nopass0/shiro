"""Faster reversible subtitles for the first word. This never authorizes actions.

Training examples are sampled in 32 ms packets. One network learns to withhold
its prediction on silence, noncommands and early ambiguous parts of commands.
The dev score values early correct previews but charges per false trigger,
including triggers on ambient sound and far-end speech.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bench.preview_rows import NAMES, TARGET
from shira.acoustic import COMMANDS
from shira.optim import optimizer, state_bytes
from shira.prefix import DIM, features

ROOT = Path("runs/vocal/word")
WIDTH = 56
LAYERS = 4
K = len(COMMANDS)


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.conv = nn.Conv1d(WIDTH, WIDTH, 3, dilation=d)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, x):
        y = self.conv(F.pad(x.transpose(1, 2), (2 * self.d, 0))).transpose(1, 2)
        return x + F.silu(self.norm(y))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enter = nn.Linear(DIM, WIDTH)
        self.mem = nn.Sequential(*[Block(1 << i) for i in range(LAYERS)])
        self.read = nn.Linear(WIDTH, K)

    def forward(self, x):
        return self.read(self.mem(self.enter(x)))


def data(folder, part):
    with np.load(folder / (NAMES[part] + ".npz"), allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    # Match resets after VAD end. During evaluation each segment has its own
    # zero history. Assign the label on the physical event timeline only.
    d["fx"] = features(d["x"].astype("f"))
    d["dt"] = (np.arange(1, d["fx"].shape[1] + 1) * 512 - d["first"][:, None]) / 16.0
    return d


def array(net):
    values = {
        "enter": net.enter.weight,
        "bias": net.enter.bias,
        "read": net.read.weight,
        "out": net.read.bias,
    }
    for i, b in enumerate(net.mem):
        values.update(
            {
                f"w{i}": b.conv.weight.transpose(1, 2),
                f"b{i}": b.conv.bias,
                f"s{i}": b.norm.weight,
                f"t{i}": b.norm.bias,
            }
        )
    return {k: v.detach().contiguous().numpy().copy() for k, v in values.items()}


def train_rows(d):
    device = "cpu"
    x = torch.tensor(d["fx"], device=device)
    key = torch.tensor(d["key"], device=device)
    group = d["key"] > 0
    # Training uses only the first segment, never the VAD tail after a reset.
    ix = np.where(d["end"].any(-1), d["end"].argmax(-1), d["x"].shape[1])
    length = np.minimum(ix, d["x"].shape[1])
    mask = np.arange(x.shape[1])[None, :] < length[:, None]
    mask &= d["mask"]
    dt = torch.tensor(d["dt"], dtype=torch.float32)
    positive = torch.tensor(np.where(group & mask.any(1))[0])
    negative = torch.tensor(np.where(~group & mask.any(1))[0])
    return x, key, dt, torch.tensor(mask), positive, negative


def step(net, p, cut, warp=False):
    x, key, dt, mask, pos, neg = p
    idx = torch.cat(
        (pos[torch.randint(len(pos), (44,))], neg[torch.randint(len(neg), (20,))])
    )
    a = dt[idx]
    valid = mask[idx]
    z = x[idx].clone()
    n, t, _ = z.shape
    if warp:
        # Simulate a different articulation speed. The timestamp/training mask
        # follow their source sample rather than the warped array index.
        row = torch.arange(n)[:, None]
        rate = torch.rand(n, 1) * 0.36 + 0.82
        origin = (-a[:, :1] / 32) + torch.randint(-3, 4, (n, 1))
        sampled = ((torch.arange(t)[None, :] - origin) * rate + origin).round().long()
        keep = (sampled >= 0) & (sampled < t)
        at = sampled.clamp(0, t - 1)
        z = z[row, at]
        a = a[row, at] / rate
        valid = valid[row, at] & keep
        # Pitch variation, piecewise-linear resampling along log frequency.
        rate = torch.rand(n, 1) * 0.17 + 0.915
        hz = (torch.arange(40)[None, :] * rate + torch.rand(n, 1) - 0.5).clamp(0, 39)
        p0 = hz.long()
        p1 = (p0 + 1).clamp(max=39)
        z0 = z[:, :, :80].reshape(n, t, 2, 40)

        def gather(f):
            return torch.gather(z0, -1, f[:, None, None, :].expand(n, t, 2, 40))

        mixed = torch.lerp(gather(p0), gather(p1), (hz - p0)[:, None, None, :])
        z[:, :, :80] = mixed.reshape(n, t, 80)
    y = key[idx, None].expand_as(a)
    good = a >= cut
    weights = valid * (0.33 + 0.67 * ((a > cut) & (a < 550)))
    weights = torch.where((y == 0) & valid, torch.ones_like(a) * 0.72, weights)
    target = torch.where(good & (a <= 840), y, 0)
    # Perturb overall level, a mild frequency response and small dropouts.
    z[:, :, :40] += torch.randn(n, 1, 40) * 0.10
    z[:, :, 80:] += torch.randn(n, 1, 1) * 0.095
    z += torch.randn_like(z) * 0.055
    z *= (torch.rand(n, z.shape[1], 1) > 0.031).float()
    offsets = torch.randint(38, (n, 1, 1))
    band = (torch.arange(40)[None, None, :] - offsets).abs() > 1
    z[:, :, :40] *= band
    z[:, :, 40:80] *= band
    logits = net(z)
    loss = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
    return (loss * weights).sum() / weights.sum().clamp_min(1.0)


@torch.no_grad()
def infer(net, d):
    x = d["fx"]
    lengths = [np.where(ends)[0] + 1 for ends in d["end"]]
    pieces = [
        (i, a, b)
        for i, ends in enumerate(lengths)
        for a, b in zip([0, *ends], [*ends, x.shape[1]], strict=True)
        if b > a
    ]
    out = np.zeros((*x.shape[:2], K), "f")
    for start in range(0, len(pieces), 96):
        rows = pieces[start : start + 96]
        m = max(b - a for i, a, b in rows)
        v = np.zeros((len(rows), m, x.shape[-1]), "f")
        for j, (i, a, b) in enumerate(rows):
            v[j, : b - a] = x[i, a:b]
        scores = net(torch.tensor(v)).softmax(-1).numpy()
        for j, (i, a, b) in enumerate(rows):
            out[i, a:b] = scores[j, : b - a]
    return out


def decide(d, p, cut, hold):
    best = p.argmax(-1)
    valid = (best > 0) & d["mask"] & (p.max(-1) >= cut)
    for k in range(1, hold):
        cover = np.pad(valid[:, :-1], ((0, 0), (1, 0)))
        prev = np.pad(best[:, :-1], ((0, 0), (1, 0)))
        valid = valid & cover & (best == prev)
    pick = valid.argmax(-1)
    key = np.where(valid.any(-1), best[np.arange(len(best)), pick], 0)
    return key, np.where(key, pick, -1)


def metrics(d, key, tick, per_class=False):
    known = d["key"] > 0
    delta = d["dt"][np.arange(len(tick)), tick]
    hit = (key == d["key"]) & known & (delta >= 0)
    false = (key > 0) & ~hit
    wrong = known & false
    fn = int(known.sum() - hit.sum() - wrong.sum())
    lag = delta[hit]
    bonus = (np.clip(700.0 - lag, 0, 600) / 450.0).sum()
    bad_stop = int((false & (key == 1)).sum())
    strength = (
        hit.sum() + bonus - 4 * wrong.sum() - 6 * (false & ~known).sum() - 10 * bad_stop
    )
    stat = {
        "score": round(float(strength), 4),
        "commands": int(known.sum()),
        "others": int((~known).sum()),
        "right": int(hit.sum()),
        "wrong": int(wrong.sum()),
        "miss": fn,
        "other_trigger": int((false & ~known).sum()),
        "stop_ok": int((hit & (key == 1)).sum()),
        "stop_wrong": bad_stop,
        "median_ms": float(np.median(lag)) if lag.size else None,
        "p90_ms": round(float(np.quantile(lag, 0.9)), 3) if lag.size else None,
    }
    if per_class:
        by_command = {}
        for k, name in enumerate(COMMANDS):
            same = hit & (d["key"] == k)
            by_command[name] = [
                int((d["key"] == k).sum()),
                int(same.sum()),
                int((false & (d["key"] == k)).sum()),
                float(np.median(delta[same])) if same.any() else None,
            ]
        stat["by_command"] = by_command
    return stat


def tune(d, p):
    rows = []
    for hold in (1, 2, 3):
        for cut in (
            0.74,
            0.80,
            0.85,
            0.88,
            0.92,
            0.95,
            0.97,
            0.98,
            0.99,
            0.995,
            0.998,
            0.999,
        ):
            stats = metrics(d, *decide(d, p, cut, hold))
            rows.append({"cut": cut, "hold": hold, **stats})
    return max(rows, key=lambda x: x["score"])


def fit(destination, folder, name, seed, delay, steps, lr, warp=False):
    destination.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = Net()
    opt = optimizer(name, net.parameters(), lr)
    tr = data(folder, 0)
    dev = data(folder, 1)
    batch = train_rows(tr)
    print(
        "sequences",
        len(tr["key"]),
        len(dev["key"]),
        len(batch[-1]),
        len(batch[-2]),
        "old",
        metrics(dev, dev["old"], dev["at"]),
        flush=True,
    )
    t = time.perf_counter()
    report = []
    top = None
    for it in range(1, steps + 1):
        net.train()
        if it > steps * 0.78:
            for group in opt.param_groups:
                group["lr"] = lr * 0.31
        loss = step(net, batch, delay, warp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.8)
        opt.step()
        if it % 125 == 0 or it == steps:
            net.eval()
            p = infer(net, dev)
            stats = tune(dev, p)
            print(
                name,
                delay,
                it,
                round(time.perf_counter() - t, 1),
                round(loss.item(), 4),
                stats,
                flush=True,
            )
            report.append({"step": it, "loss": round(loss.item(), 6), **stats})
            if top is None or stats["score"] > top["score"]:
                top = report[-1]
                np.savez(
                    destination / "preview.npz",
                    **array(net),
                    cut=np.float32(stats["cut"]),
                    hold=stats["hold"],
                )
    sha = hashlib.sha256((destination / "preview.npz").read_bytes()).hexdigest()
    metrics_fit = {
        "seed": seed,
        "delay": delay,
        "optimizer": name,
        "warp": warp,
        "lr": lr,
        "steps": steps,
        "train": len(tr["key"]),
        "dev": len(dev["key"]),
        "params": sum(p.numel() for p in net.parameters()),
        "optimizer_bytes": state_bytes(opt),
        "winner": top,
        "history": report,
        "sha256": sha,
    }
    (destination / "fit.json").write_text(json.dumps(metrics_fit, indent=2) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("destination", type=Path)
    a.add_argument("--folder", type=Path, default=TARGET)
    a.add_argument("--name", choices=("shira", "adamw"), default="shira")
    a.add_argument("--seed", type=int, default=89135)
    a.add_argument("--delay", type=int, default=208)
    a.add_argument("--steps", type=int, default=2000)
    a.add_argument("--lr", type=float, default=0.003)
    a.add_argument("--warp", action="store_true")
    fit(**vars(a.parse_args()))
