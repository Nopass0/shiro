"""Compress Russian intent and support-question understanding into two heads.

The heads predict a goal and a support topic from a shared encoding. No utterance is executed by this module.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .corpus import dialogue, internet, permitted
from .language import QUOTES, clean
from .optim import optimizer
from .plan_data import wording
from .plan_tokens import Goal
from .semantic import Meaning


def samples(n):
    rng = random.Random(320)
    seen = set()
    data = []

    def add(q, g, intent, valid):
        q = clean(QUOTES.sub(" объект ", q))
        if not q or q in seen:
            return
        seen.add(q)
        data.append((q, int(g), intent, int(valid)))

    for j, (_, _, examples, _) in enumerate(dialogue(), 1):
        for i, q in enumerate(examples):
            for pre in ["", "широ ", "скажи ", "привет ", "подскажи пожалуйста "]:
                add(pre + q, Goal.CHAT, j, i == len(examples) - 1)
    for valid in (True, False):
        for i in range(18000 if valid else n):
            goal = Goal(rng.randrange(len(Goal)))
            add(wording(rng, goal, valid), goal, 0, valid)
    keep = 0
    for src, q, a in internet(Path("data/raw")):
        if permitted(q, a) and 9 < len(q) < 125 and len(q.split()) <= 14:
            add(q, Goal.CHAT, 0, keep % 10 == 0)
            keep += 1
        if keep >= 6500:
            break
    print("unique", len(data), flush=True)
    return data


def pack(folder, model, force):
    path = folder / "router.npz"
    if path.exists() and not force:
        with np.load(path) as f:
            return [torch.tensor(f[k]) for k in f.files]
    data = samples(80000)
    encoder = Meaning(model, threads=2)
    data.sort(key=lambda row: len(row[0]))
    q, g, faq, split = zip(*data)
    vecs = []
    for i in range(0, len(q), 96):
        vecs.append(encoder.encode(q[i : i + 96]))
        if i % 4800 == 0:
            print("encode", i, flush=True)
    arrays = [np.concatenate(vecs), np.asarray(g), np.asarray(faq), np.asarray(split)]
    folder.mkdir(exist_ok=True, parents=True)
    np.savez(path, *arrays)
    return [torch.tensor(x) for x in arrays]


class Heads(nn.Module):
    def __init__(self, answers):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(312, 256),
            nn.SiLU(),
            nn.Dropout(0.13),
            nn.Linear(256, 192),
            nn.SiLU(),
        )
        self.goal = nn.Linear(192, len(Goal))
        self.faq = nn.Linear(192, answers + 1)

    def forward(self, x):
        y = self.enc(x)
        return self.goal(y), self.faq(y)


def run(a):
    torch.manual_seed(66)
    torch.set_num_threads(a.threads)
    x, g, f, split = pack(a.cache, a.model, a.force)
    avg = x[split == 0].mean(0)
    std = x[split == 0].std(0).clamp_min(0.01)
    x = (x - avg) / std
    group = torch.where(split == 0)[0]
    check = torch.where(split == 1)[0]
    weights = (1.0 / torch.bincount(g[group])[g[group]].float()) ** 0.78
    weights[f[group] > 0] *= 18
    net = Heads(int(f.max()))
    opt = optimizer(a.optimizer, net.parameters(), a.lr)
    a.out.mkdir(parents=True, exist_ok=True)
    best = -1
    log = []
    for step in range(a.steps + 1):
        if step % 100 == 0:
            net.eval()
            with torch.no_grad():
                y, z = net(x[check])
                true = g[check]
                p = f[check]
                acc = float((y.argmax(-1) == true).float().mean())
                balanced = float(
                    torch.stack(
                        [
                            (y[true == i].argmax(-1) == i).float().mean()
                            for i in range(len(Goal))
                            if (true == i).any()
                        ]
                    ).mean()
                )
                pos = float((z[p > 0].argmax(-1) == p[p > 0]).float().mean())
                neg = float((z[p == 0].argmax(-1) == 0).float().mean())
                score = balanced + 0.25 * acc + 0.35 * pos + neg
                row = dict(
                    step=step,
                    accuracy=acc,
                    balanced=balanced,
                    faq=pos,
                    reject_unrelated=neg,
                )
                log.append(row)
                if score > best:
                    best = score
                    win = step
                    np.savez(
                        a.out / "router.npz",
                        avg=avg.numpy(),
                        std=std.numpy(),
                        **{n: p.detach().numpy() for n, p in net.named_parameters()},
                    )
                if step % 400 == 0:
                    print(row, flush=True)
            net.train()
        if step == a.steps:
            break
        ix = group[torch.multinomial(weights, 192, replacement=True)]
        y, z = net(x[ix] + torch.randn(192, 312) * 0.12)
        loss = F.cross_entropy(
            y, g[ix], label_smoothing=0.028
        ) + 0.55 * F.cross_entropy(z, f[ix], label_smoothing=0.022)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = a.lr * (
            0.15 + 0.85 * np.cos(np.pi * 0.5 * step / a.steps) ** 2
        )
        opt.step()
    report = dict(
        train=len(group),
        validation=len(check),
        history=log,
        best_step=win,
        optimizer=a.optimizer,
    )
    (a.out / "router.json").write_text(json.dumps(report, indent=2) + "\n")
    print("best", log[win // 100])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path(".local/models"))
    p.add_argument("--cache", type=Path, default=Path("data/cache"))
    p.add_argument("--out", type=Path, default=Path("runs/router"))
    p.add_argument("--steps", type=int, default=2800)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--force", action="store_true")
    p.add_argument("--optimizer", default="shira")
    p.add_argument("--lr", type=float, default=0.0028)
    run(p.parse_args())
