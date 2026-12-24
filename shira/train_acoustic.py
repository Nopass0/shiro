"""Isolated Russian keywords, split by recording day with unseen background speech."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

from .acoustic import COMMANDS, cmvn, spectrum
from .optim import optimizer, state_bytes


def raw():
    from bench.fleurs import recordings

    for f in sorted(Path("data/raw/speech/ru").glob("*/*.wav")):
        x, hz = sf.read(f, dtype="float32")
        assert hz == 16000 and len(x) <= 16000
        label = COMMANDS.index(f.parent.name) if f.parent.name in COMMANDS else 0
        key = f.name[:10]
        split = (
            2
            if key in ("2023-06-23", "2023-06-26")
            else 1
            if key
            in ("2023-08-26", "2023-08-27", "2023-08-17", "2023-08-21", "2023-08-15")
            else 0
        )
        yield split, label, np.pad(x, (0, 16000 - len(x)))
    for i, (_, _, pcm) in enumerate(recordings()):
        split = 2 if i % 8 == 0 else 1 if i % 8 == 1 else 0
        for j in range(0, len(pcm) - 16000, 32000):
            yield split, 0, pcm[j : j + 16000].astype(np.float32) / 32768


def prepare(path):
    x = []
    y = []
    split = []
    for s, l, pcm in raw():
        data = np.pad(pcm, (240, 0))
        x.append(spectrum(data))
        y.append(l)
        split.append(s)
    np.savez(path, x=np.stack(x), y=np.asarray(y), s=np.asarray(split))


def data(path):
    if not path.exists():
        prepare(path)
    with np.load(path) as z:
        x = torch.from_numpy(z["x"])
        y = torch.from_numpy(z["y"])
        s = torch.from_numpy(z["s"])
    return [(x[s == k], y[s == k]) for k in (0, 1, 2)]


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        c = 1
        for out, stride in [(20, 2), (28, 2), (36, 1), (48, 2), (64, (2, 1))]:
            layers.extend(
                [
                    nn.Conv2d(c, out, 3, stride, padding=1, bias=False),
                    nn.BatchNorm2d(out),
                    nn.SiLU(),
                ]
            )
            c = out
        self.enc = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(320, 96),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(96, len(COMMANDS)),
        )

    def forward(self, mel):
        return self.head(self.enc(mel).mean(2).flatten(1))


def augment(x, rng):
    b, t, f = x.shape
    x = x - np.max(x, axis=(1, 2), keepdims=True)
    speed = rng.uniform(0.81, 1.19, (b, 1))
    ti = np.linspace(-50, 49, t)[None, :] * speed + 50 + rng.uniform(-22, 22, (b, 1))
    hz = np.arange(f)[None, :] * rng.uniform(0.93, 1.07, (b, 1)) + rng.uniform(
        -1.0, 1.0, (b, 1)
    )
    shift = np.clip(np.round(ti), 0, t - 1).astype(int)
    scale = np.clip(np.round(hz), 0, f - 1).astype(int)
    d = x[np.arange(b)[:, None, None], shift[:, :, None], scale[:, None, :]]
    d += rng.standard_normal((b, 1, f)).astype(np.float32) * 0.65
    d[(ti < 0) | (ti > 99)] = -19.0
    m1 = np.abs(rng.integers(0, t, (b, 1)) - np.arange(t)) < rng.integers(0, 6, (b, 1))
    m2 = np.abs(rng.integers(0, f, (b, 1)) - np.arange(f)) < rng.integers(0, 3, (b, 1))
    d[m1[:, :, None] | m2[:, None, :]] = -15
    floor = rng.uniform(-21.0, -7.0, (b, 1, 1)) + rng.standard_normal(d.shape) * 1.15
    return torch.tensor(cmvn(np.logaddexp(d, floor)), dtype=torch.float32)[:, None]


@torch.no_grad()
def evaluate(net, d):
    net.eval()
    x, y = d
    p = torch.cat(
        [net(t) for t in torch.from_numpy(cmvn(x.numpy()))[:, None].split(100)]
    ).softmax(-1)
    m, j = p.max(-1)
    fixed = torch.where(m >= 0.82, j, 0)
    per = {k: int((j[y == i] == i).sum()) for i, k in enumerate(COMMANDS)}
    n = {k: int((y == i).sum()) for i, k in enumerate(COMMANDS)}
    avg = lambda z: round(float(z.float().mean()), 5) if len(z) else 0.0
    report = dict(
        total=len(y),
        correct=int((j == y).sum()),
        balanced=sum(per[k] / max(n[k], 1) for k in per) / len(per),
        correct_by_word=per,
        n=n,
        stop_hit_82=int(((fixed == 1) & (y == 1)).sum()),
        stop_fp_82=int(((fixed == 1) & (y != 1)).sum()),
        recall_82=avg((fixed == y)[y != 0]),
        false_command_82=avg((fixed != 0)[y == 0]),
    )
    return report


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    (x, y), val, test = data(Path("data/cache/words.npz"))
    y = y.numpy()
    x = x.numpy()
    weights = 1.0 / np.bincount(y)[y]
    weights[y == 0] *= 4.5
    weights /= weights.sum()
    net = Tiny()
    opt = optimizer(a.opt, net.parameters(), a.lr)
    t = time.perf_counter()
    best = -1
    hist = []
    for i in range(a.steps + 1):
        if i % 150 == 0 or i == a.steps:
            row = evaluate(net, val)
            hist.append(dict(step=i, seconds=round(time.perf_counter() - t, 2), **row))
            score = (
                row["balanced"]
                + 0.25 * row["recall_82"]
                - row["false_command_82"]
                - row["stop_fp_82"] * 0.08
            )
            print(
                i,
                round(score, 3),
                row["stop_hit_82"],
                row["stop_fp_82"],
                round(time.perf_counter() - t, 1),
                flush=True,
            )
            if score > best:
                best = score
                win = {k: v.clone() for k, v in net.state_dict().items()}
                step = i
        if i == a.steps:
            break
        net.train()
        idx = rng.choice(len(x), 64, p=weights)
        clean = augment(x[idx], rng)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(clean), torch.tensor(y[idx]), label_smoothing=0.025)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.4, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = (
            a.lr
            * min(1.0, (i + 1) / 90)
            * (0.1 + 0.9 * np.cos(i / a.steps * np.pi * 0.5) ** 2)
        )
        opt.step()
    net.load_state_dict(win)
    report = dict(
        optimizer=a.opt,
        seed=a.seed,
        lr=a.lr,
        parameters=sum(p.numel() for p in net.parameters()),
        opt_bytes=state_bytes(opt),
        training_size=len(y),
        history=hist,
        best_step=step,
        test=evaluate(net, test),
    )
    a.out.mkdir(exist_ok=True, parents=True)
    (a.out / "commands.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.onnx.export(
        net,
        torch.zeros(1, 1, 100, 40),
        str(a.out / "commands.onnx"),
        input_names=["mel"],
        output_names=["scores"],
        opset_version=17,
        dynamo=False,
    )
    print(report["test"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/commands"))
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--opt", default="shira")
    p.add_argument("--steps", type=int, default=3300)
    p.add_argument("--seed", type=int, default=708)
    run(p.parse_args())
