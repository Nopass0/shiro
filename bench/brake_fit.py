"""Compare early vs complete-word learning for an independent stop-only net."""

from __future__ import annotations

import argparse
import json
import math
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shira.prefix import DIM, features
from shira.row_clock import RowClock

WIDTH = 32
DILATIONS = (1, 2, 4)
HISTORY = 15


class Layer(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.d = dilation
        self.conv = nn.Conv1d(WIDTH, WIDTH, 3, dilation=dilation)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, x):
        y = self.conv(F.pad(x.transpose(1, 2), (2 * self.d, 0))).transpose(1, 2)
        return x + F.silu(self.norm(y))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(DIM, WIDTH)
        self.layers = nn.Sequential(*(Layer(d) for d in DILATIONS))
        self.out = nn.Linear(WIDTH, 2)

    def forward(self, x):
        return self.out(self.layers(self.head(x)))

    def arrays(self):
        w = {
            "head": self.head.weight,
            "bias": self.head.bias,
            "out": self.out.weight,
            "end": self.out.bias,
        }
        for j, b in enumerate(self.layers):
            for k, v in zip(
                "wbst",
                [
                    b.conv.weight.permute(0, 2, 1),
                    b.conv.bias,
                    b.norm.weight,
                    b.norm.bias,
                ],
                strict=True,
            ):
                w[k + str(j)] = v
        return {k: v.detach().contiguous().numpy().copy() for k, v in w.items()}


def dataset(file):
    with np.load(file, allow_pickle=False) as z:
        d = {k: z[k] for k in z}
    d["x"] = features(d["x"].astype("f"))
    d["target"] = d["key"] == 1
    d["origin"] = d["first"] / 16
    d["duration"] = (d["last"] - d["first"]) / 16
    d["dt"] = 32 * (1 + np.arange(d["x"].shape[1])) - d["origin"][:, None]
    return d


def examples(d, early):
    x = torch.from_numpy(d["x"])
    stop = d["target"][:, None]
    lag = d["dt"]
    dur = d["duration"][:, None]
    threshold = (
        np.clip(dur * 0.68, 160, 335) if early else np.clip(dur * 0.94, 192, 540)
    )
    hot = stop & (lag >= threshold) & (lag <= dur + 145)
    y = torch.tensor(hot, dtype=torch.long)
    usable = d["mask"]
    # Avoid a hard negative just after the labelled vowel.
    valid = (
        ~stop | ((lag < threshold - 70) | (lag >= threshold) & (lag <= dur + 145))
    ) & usable
    w = torch.tensor(np.where(valid, 1.0, 0.012), dtype=torch.float32)
    w *= 1 + 2.5 * y
    kinds = d["kind"]
    synth = np.isin(kinds, ["natasha", "dmitri"])
    pools = [
        np.flatnonzero((d["target"] == k) & (synth == s))
        for k, s in [(1, 0), (1, 1), (0, 1), (0, 0)]
    ]
    if any(not len(q) for q in pools):
        raise ValueError("empty class")
    return x, y, w, pools


def train_step(net, batch, rng):
    x, y, w, pools = batch
    ids = np.concatenate(
        [rng.choice(q, n) for q, n in zip(pools, [9, 9, 9, 21], strict=True)]
    )
    z = x[ids].clone()
    n = len(ids)
    noise = torch.randn(n, 1, 40) * 0.085
    z[:, :, :40] += noise
    z[:, :, 80:] += torch.randn(n, 1, 1) * 0.1
    z += torch.randn_like(z) * 0.04
    z *= torch.rand(n, z.shape[1], 1) > 0.018
    loc = torch.randint(0, 40, (n, 1, 1))
    band = (torch.arange(40)[None, None, :] - loc).abs() > torch.randint(
        0, 3, (n, 1, 1)
    )
    z[:, :, :40] *= band
    z[:, :, 40:80] *= band
    logits = net(z)
    err = F.cross_entropy(logits.transpose(1, 2), y[ids], reduction="none")
    return (err * w[ids]).sum() / w[ids].sum().clamp_min(1.0)


@torch.no_grad()
def infer(net, d):
    x = d["x"]
    pieces = []
    for i, v in enumerate(d["end"]):
        cut = np.flatnonzero(v) + 1
        pieces.extend(
            (i, a, b)
            for a, b in zip([0, *cut], [*cut, x.shape[1]], strict=True)
            if b > a
        )
    scores = np.zeros(d["mask"].shape, dtype="f")
    for off in range(0, len(pieces), 128):
        block = pieces[off : off + 128]
        z = np.zeros((len(block), max(b - a for i, a, b in block), DIM), "f")
        for j, (i, a, b) in enumerate(block):
            z[j, : b - a] = x[i, a:b]
        out = net(torch.from_numpy(z))
        odds = (out[:, :, 1] - out[:, :, 0]).numpy()
        for j, (i, a, b) in enumerate(block):
            scores[i, a:b] = odds[j, : b - a]
    return scores


def measure(d, odds, cut, hold):
    hit = (odds >= cut) & d["mask"]
    for _ in range(hold - 1):
        hit[:, 1:] &= hit[:, :-1].copy()
        hit[:, 0] = False
    any_hit = hit.any(axis=1)
    lag = d["dt"][np.arange(len(hit)), hit.argmax(axis=1)]
    proper = (lag >= 96) & (lag <= d["duration"] + 320)
    pos = d["target"]
    ok = any_hit & pos & proper
    vals = lag[ok]
    miss = int(pos.sum() - ok.sum())
    errors = int((any_hit & ~ok).sum())
    p = np.percentile(vals, [50, 95]) if len(vals) else [999, 999]
    return {
        "cut": round(float(cut), 6),
        "hold": hold,
        "correct": int(ok.sum()),
        "wrong": errors,
        "targets": int(pos.sum()),
        "controls": int((~pos).sum()),
        "median": round(float(p[0]), 1),
        "p95": round(float(p[1]), 1),
        "miss": miss,
        "rank": int(
            1000 * errors + miss * 22 + np.sum(np.maximum(vals - 220, 0) / 120)
        ),
    }


def choose(d, scores):
    rows = []
    for hold in (1, 2, 3):
        for p in (0.85, 0.92, 0.96, 0.98, 0.99, 0.995, 0.999, 0.9995, 0.9999):
            rows.append(measure(d, scores, math.log(p / (1 - p)), hold))
    return min(
        rows, key=lambda q: (q["rank"], q["wrong"], q["p95"], q["hold"] == 1, -q["cut"])
    )


def run(a, early, method, seed, batch, dev):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Net()
    initial = 0.002 if method == "adam" else 0.0022
    solver = (
        torch.optim.AdamW(model.parameters(), lr=initial)
        if method == "adam"
        else RowClock(model.parameters(), lr=initial, packing="bf16")
    )
    logs = []
    tag = ("early" if early else "late") + f"-{method}-{seed}"
    start = time.perf_counter()
    best = 10**9
    for step in range(1, a.steps + 1):
        for group in solver.param_groups:
            group["lr"] = initial * (
                0.12
                + 0.88
                * min(1.0, step / 40)
                * (0.5 + 0.5 * math.cos(math.pi * step / a.steps))
            )
        solver.zero_grad(set_to_none=True)
        loss = train_step(model, batch, rng)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        solver.step()
        if step % 100 == 0 or step == a.steps:
            model.eval()
            scores = infer(model, dev)
            row = choose(dev, scores)
            row.update(step=step, loss=round(float(loss.detach()), 5))
            if row["rank"] < best:
                best = row["rank"]
                pick = row
                np.savez_compressed(
                    a.out / (tag + ".npz"),
                    version=np.int32(1),
                    cut=np.float32(row["cut"]),
                    hold=np.int32(row["hold"]),
                    **model.arrays(),
                )
                np.save(a.out / (tag + ".npy"), scores)
            logs.append(row)
            if step % 400 == 0 or step == 100:
                print(tag, step, row, flush=True)
            model.train()
    return {
        "tag": tag,
        "best": pick,
        "trace": logs,
        "seconds": round(time.perf_counter() - start, 2),
        "parameters": sum(p.numel() for p in model.parameters()),
        "state_bytes": sum(
            v.numel() * v.element_size()
            for d in solver.state.values()
            for v in d.values()
            if torch.is_tensor(v)
        ),
        "sha256": sha256((a.out / (tag + ".npz")).read_bytes()).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--feature", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--seed", type=int, nargs="+", default=[341])
    p.add_argument(
        "--method", nargs="+", choices=["adam", "row"], default=["adam", "row"]
    )
    p.add_argument(
        "--mode", nargs="+", choices=["early", "late"], default=["early", "late"]
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    tr = dataset(a.feature / "train.npz")
    dev = dataset(a.feature / "dev.npz")
    rows = []
    for seed in a.seed:
        for method in a.method:
            for mode in a.mode:
                result = run(
                    a, mode == "early", method, seed, examples(tr, mode == "early"), dev
                )
                rows.append(result)
                print(result["tag"], result["best"], result["state_bytes"], flush=True)
                (a.out / "report.json").write_text(
                    json.dumps(rows, indent=2) + "\n", encoding="utf8"
                )


if __name__ == "__main__":
    main()
