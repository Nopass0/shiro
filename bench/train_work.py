"""Train a compact next-operation network on public observations, no engine state."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bench.deskwork import trajectory
from shira.work_policy import (
    NFEAT,
    attributes,
    files_and_choices,
    identity,
    positions,
    source,
    terms,
    vector,
)


def cases(split, n, variants):
    # One validation and one unobserved scenario per domain, two for train.
    kinds = {"train": [0, 1], "validation": [2], "test": [3]}[split]
    offset = {"train": 101, "validation": 310000, "test": 520000}[split]
    for i in range(n):
        scene = i % 6 * 4 + kinds[(i // 6) % len(kinds)]
        k = variants[((i // 12) + i) % len(variants)]
        opt = {} if not k else {"wording": k}
        yield list(trajectory(scene, i + offset, 24 + (i * 37) % 1977, **opt))


def lexicon(n, variants):
    stats = Counter()
    actions = set()
    for path in cases("train", n, variants):
        stats.update(set(terms(source(path[-1][0]))))
        for obs, _ in path:
            actions.update(identity(c) for c in files_and_choices(obs))
    return sorted(
        k for k, v in stats.items() if v >= max(3, n * 0.025) and v < n * 0.98
    ), sorted(actions)


def corpus(split, n, variants, lex, labels):
    vocab = {t: i for i, t in enumerate(lex)}
    ids = {t: i for i, t in enumerate(labels)}
    features = []
    references = []
    for path in cases(split, n, variants):
        anchors = {}
        pos = positions(source(path[0][0])[0])
        for obs, key in path:
            texts = source(obs)
            if texts not in anchors:
                anchors[texts] = len(features)
                features.append(vector(texts, vocab))
            choices = files_and_choices(obs)
            visits = [ids[identity(c)] for c in choices]
            values = attributes(choices, texts, pos)
            target = next(j for j, c in enumerate(choices) if c["id"] == key)
            references.append((anchors[texts], visits, values, target))
    rows = len(references)
    width = max(len(r[1]) for r in references)
    links = np.zeros(rows, np.int64)
    slots = np.full((rows, width), -1, np.int64)
    flags = np.zeros((rows, width, NFEAT), np.float32)
    correct = np.zeros(rows, np.int64)
    for j, (ref, visits, g, k) in enumerate(references):
        links[j] = ref
        slots[j, : len(visits)] = visits
        flags[j, : len(visits)] = g
        correct[j] = k
    return tuple(
        map(torch.from_numpy, [np.stack(features), links, slots, flags, correct])
    )


class DeskNet(nn.Module):
    def __init__(self, n, d):
        super().__init__()
        self.embed = nn.Parameter(torch.randn(n, 64) * 0.04)
        self.bias = nn.Parameter(torch.zeros(64))
        self.head = nn.Parameter(torch.randn(d, 64) * 0.1)
        self.prior = nn.Parameter(torch.zeros(d))
        self.linear = nn.Parameter(torch.randn(NFEAT, 16) * 0.24)
        self.shift = nn.Parameter(torch.randn(d, 16) * 0.36)
        self.out = nn.Parameter(torch.randn(16) * 0.32)

    def forward(self, x, ids, g):
        query = F.silu(x @ self.embed + self.bias)
        all_scores = query @ self.head.T + self.prior
        pos = ids.clamp_min(0)
        joint = all_scores.gather(1, pos)
        menu = F.silu(g @ self.linear + self.shift[pos]) @ self.out
        return (joint + menu).masked_fill(ids < 0, -10000)


@torch.no_grad()
def score(net, data, cases):
    feats, link, slots, geo, y = data
    scores = net(feats[link], slots, geo)
    ok = scores.argmax(1) == y
    conf = (scores * 0.72).softmax(-1).amax(1)
    return {
        "loss": round(float(F.cross_entropy(scores, y)), 6),
        "correct": int(ok.sum()),
        "total": len(y),
        "exact_traces": int(ok.reshape(cases, -1).all(dim=1).sum()),
        "below_gate": int((conf < 0.65).sum()),
        "accepted_wrong": int(((conf >= 0.65) & (~ok)).sum()),
    }


def run(a):
    torch.manual_seed(7731)
    torch.set_num_threads(1)
    t = time.monotonic()
    lex, actions = lexicon(min(300, a.train), a.wording)
    print("terms", len(lex), "operations", len(actions), flush=True)
    train = corpus("train", a.train, a.wording, lex, actions)
    dev = corpus("validation", a.dev, a.wording, lex, actions)
    net = DeskNet(len(lex), len(actions))
    if a.optimizer == "shiro":
        from shira.optim import ShiraStep

        opt = ShiraStep(net.parameters(), lr=a.lr, weight_decay=0.005)
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    a.out.mkdir(exist_ok=True, parents=True)
    report = {
        "train": a.train,
        "validation": a.dev,
        "wording": a.wording,
        "optimizer": a.optimizer,
        "lr": a.lr,
        "seed": 7731,
        "parameters": sum(w.numel() for w in net.parameters()),
        "epochs": [],
    }
    best = None
    ckpt = a.out / "desk.npz"
    x, link, ids, g, y = train
    for i in range(a.epochs + 1):
        if i:
            opt.param_groups[0]["lr"] = a.lr * (
                0.06 + 0.94 * math.cos(0.5 * math.pi * i / a.epochs) ** 2
            )
            for indices in torch.randperm(len(y)).split(512):
                opt.zero_grad(set_to_none=True)
                logits = net(x[link[indices]], ids[indices], g[indices])
                loss = F.cross_entropy(logits, y[indices])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
                opt.step()
        if i % 2 and i != a.epochs:
            continue
        val = score(net, dev, a.dev)
        print(i, val, round(time.monotonic() - t, 2), flush=True)
        report["epochs"].append({"epoch": i, **val})
        key = (val["exact_traces"], val["correct"], -val["below_gate"], -val["loss"])
        if best is None or key > best:
            best = key
            report["best"] = i
            np.savez_compressed(
                ckpt,
                vocab=np.asarray(lex),
                actions=np.asarray(actions),
                **{k: v.detach().numpy() for k, v in net.state_dict().items()},
            )
        (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    report["elapsed"] = round(time.monotonic() - t, 3)
    (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lr", type=float, default=0.008)
    p.add_argument("--optimizer", choices=["adam", "shiro"], default="adam")
    p.add_argument("--train", type=int, default=960)
    p.add_argument("--dev", type=int, default=180)
    p.add_argument("--wording", type=int, nargs="+", default=[0])
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--out", type=Path, default=Path("runs/desk-base"))
    run(p.parse_args())
