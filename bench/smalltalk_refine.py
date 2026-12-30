"""Teach short conversational plans from a trainer that is not shipped to the client."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shira.optim import optimizer, state_bytes
from shira.reply_tokens import (
    BODIES,
    ENDS,
    IN,
    MOVES,
    PREFACES,
    SIZES,
    TAGS,
    TOPICS,
    WIDTH,
    Thread,
    cue,
    next_thread,
)


def lesson(tag, prior, style, length):
    # Topic token, transition, main phrase, short lead-in, question.
    name = TAGS[tag]
    if name == "skip":
        raise ValueError()
    if tag < len(TOPICS):
        topic, move = tag, "open"
        if prior.topic == tag and prior.move >= 0:
            move = "other"
        elif prior.topic >= 0 and name == "win":
            topic, move = prior.topic, "done"
    else:
        topic, move = prior.topic, name[1:]
        if topic < 0:
            if move == "done":
                topic, move = TOPICS.index("win"), "open"
            elif move == "doubt":
                topic, move = TOPICS.index("worry"), "open"
            elif move == "listen":
                topic = TOPICS.index("lonely")
            else:
                return
    topic_name = TOPICS[topic]
    previous = BODIES[prior.body] if prior.body >= 0 else ""
    soft = topic_name in (
        "sad",
        "worry",
        "tired",
        "lonely",
        "sleep",
        "conflict",
        "mistake",
        "game",
    )
    fun = topic_name in (
        "win",
        "drawing",
        "writing",
        "boredom",
        "opinion",
        "distraction",
    )
    lead, body, end = "none", "first", "none"
    compact = length == 0
    if move == "open":
        if not compact:
            if style == 1 and (soft or not fun):
                lead = "own" if soft else "gentle"
            elif style == 2 and not soft:
                lead = "bright" if topic_name == "win" else ("own" if fun else "ready")
            elif style == 0 and not soft:
                lead = "own" if fun else "serious"
            else:
                lead = "own"
            if length == 2 and topic_name not in (
                "win",
                "lonely",
                "sad",
                "worry",
                "tired",
                "sleep",
                "speech",
                "conflict",
                "opinion",
                "skill",
                "many",
                "decision",
                "mistake",
            ):
                end = "ask"
    elif move == "next":
        if prior.quiet:
            body = "stay"
        elif previous in (
            "variant",
            "second",
            "simple",
            "then",
            "follow",
            "success",
            "continue",
        ):
            body = (
                "question" if not prior.asked and previous != "question" else "follow"
            )
        else:
            body = "then"
        if not compact and not soft and body == "then":
            lead = "got"
    elif move == "easier":
        body = "reduce" if previous in ("simple", "reduce") else "simple"
        if not compact and not soft and previous != "simple":
            lead = "got"
    elif move == "other":
        if prior.alternate:
            body = "second" if not prior.second else "another"
        else:
            body = "variant"
        if not compact and not soft:
            lead = "choice" if style != 2 else "ready"
    elif move == "why":
        if previous in ("reason", "justify", "stay", "listen", "listen_more"):
            body = "clarify"
        elif previous in (
            "second",
            "variant",
            "another",
            "question",
            "follow",
            "simple",
            "reduce",
            "success",
        ):
            body = "justify"
        else:
            body = "reason"
    elif move == "doubt":
        body = "support" if previous == "risk" or prior.quiet else "risk"
        if style == 1 and not compact and previous != "risk" and not prior.quiet:
            lead = "gentle"
    elif move == "listen":
        body = "listen_more" if previous in ("listen", "stay") else "listen"
    elif move == "done":
        body = "acknowledge" if prior.quiet or previous == "success" else "success"
        if not compact and not (prior.quiet or soft):
            lead = "warm" if style == 2 else "got"
    elif move == "thanks":
        body = "welcome" if previous != "welcome" else "stay"
    return (
        topic,
        MOVES.index(move),
        BODIES.index(body),
        PREFACES.index(lead),
        ENDS.index(end),
    )


def cases(seed, n, max_len):
    rng = Random(seed)
    seen = {}
    for i in range(n):
        prior = Thread()
        for j in range(rng.randint(2, max_len)):
            tag = (
                rng.randrange(len(TOPICS))
                if rng.random() < (0.85 if j == 0 else 0.15)
                else rng.randrange(len(TOPICS), len(TAGS) - 1)
            )
            if prior.topic >= 0 and rng.random() < 0.1:
                tag = prior.topic
            st, le = rng.randrange(3), rng.randrange(3)
            correct = lesson(tag, prior, st, le)
            if not correct:
                continue
            key = (tag, prior, st, le)
            seen[key] = correct
            prior = next_thread(prior, correct)
    return seen


def tensors(rows):
    keys = list(rows)
    condensed = np.array([cue(*k) for k in keys], np.float32)
    answers = np.array([rows[k] for k in keys], np.int64)
    return torch.from_numpy(condensed), torch.from_numpy(answers)


class Denoise(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(IN, 160)
        self.inner = nn.Linear(160, 160)
        self.out = nn.Linear(160, WIDTH)

    def forward(self, condition, tokens, keep):
        values = []
        for k, v in enumerate(SIZES):
            values.append(F.one_hot(tokens[:, k], v).float() * keep[:, k : k + 1])
        x = F.silu(self.stem(torch.cat([condition, *values], 1)))
        return self.out(x + F.silu(self.inner(x))).split(SIZES, dim=1)

    def export(self):
        return {
            key.replace(".", "_"): v.detach().cpu().numpy().T.copy()
            for key, v in self.state_dict().items()
        }


@torch.no_grad()
def metrics(net, d):
    x, y = d
    len(x)
    choices = torch.zeros_like(y)
    filled = torch.zeros_like(y, dtype=torch.bool)
    history = []
    for cnt in (2, 4, 5):
        logit = net(x, choices, filled)
        step = []
        for k, z in enumerate(logit):
            prob, pred = z.softmax(1).max(1)
            choices[:, k] = torch.where(filled[:, k], choices[:, k], pred)
            step.append(prob.masked_fill(filled[:, k], -1.0))
        order = torch.stack(step, 1).argsort(dim=1, descending=True, stable=True)
        filled.scatter_(1, order[:, : cnt - int(filled[0].sum())], True)
        accuracy = choices == y
        history.append(
            {"correct": int(accuracy.all(1).sum()), "slots": accuracy.sum(0).tolist()}
        )
    return history


def train(opt):
    begin = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(opt.seed)
    rng = torch.Generator().manual_seed(opt.seed + 1)
    source = cases(opt.seed, opt.n, 6)
    dev = {
        k: v
        for k, v in cases(opt.seed + 1, max(4000, opt.n // 4), 8).items()
        if k not in source
    }
    x, y = tensors(source)
    xdev, ydev = tensors(dev)
    net = Denoise()
    dest = opt.dest
    dest.mkdir(parents=True, exist_ok=True)
    stats = {
        "args": {**vars(opt), "dest": str(dest)},
        "params": sum(p.numel() for p in net.parameters()),
        "train": len(x),
        "val": len(xdev),
        "digest": hashlib.sha256(x.numpy().tobytes() + y.numpy().tobytes()).hexdigest(),
        "before": metrics(net, (xdev, ydev)),
        "history": [],
    }
    trainer = optimizer(opt.optim, net.parameters(), opt.lr)
    print("start", stats["params"], len(x), len(xdev), stats["before"][0], flush=True)
    best = -1
    for epoch in range(1, opt.epochs + 1):
        losses = []
        for group in trainer.param_groups:
            group["lr"] = opt.lr * (
                0.2 + 0.8 * math.cos((epoch - 1) / opt.epochs * math.pi / 2) ** 2
            )
        for ix in torch.randperm(len(x), generator=rng).split(384):
            yn = y[ix]
            r = torch.rand(len(ix), 1, generator=rng)
            visible = torch.rand(yn.shape, generator=rng) < ((r > 0.38).float() * 0.66)
            full = visible.all(1)
            visible[full, 2] = False
            target = yn.clone()
            corrupt = visible & (torch.rand(yn.shape, generator=rng) < 0.08)
            for i, v in enumerate(SIZES):
                target[corrupt[:, i], i] = torch.randint(
                    v, (int(corrupt[:, i].sum()),), generator=rng
                )
            if opt.single:
                visible.fill_(False)
            chunks = net(x[ix], target, visible)
            err = torch.stack(
                [
                    F.cross_entropy(z, yn[:, k], reduction="none")
                    for k, z in enumerate(chunks)
                ],
                1,
            )
            loss = (
                (err * (1.0 - 0.93 * visible.float() + 0.93 * corrupt.float()))
                .sum(1)
                .mean()
            )
            trainer.zero_grad(set_to_none=True)
            loss.backward()
            trainer.step()
            losses.append(float(loss.detach()))
        report = metrics(net, (xdev, ydev))
        avg = round(float(np.mean(losses)), 6)
        stats["history"].append({"loss": avg, "report": report})
        score = report[-1 if not opt.single else 0]["correct"]
        if score > best:
            best = score
            stats["best"] = epoch
            np.savez(dest / "decoder.npz", **net.export())
        if epoch == 1 or epoch % 4 == 0:
            print(
                epoch, avg, [r["correct"] for r in report], "of", len(xdev), flush=True
            )
    stats.update(
        seconds=round(time.monotonic() - begin, 3),
        opt_bytes=state_bytes(trainer),
        model_sha256=hashlib.sha256((dest / "decoder.npz").read_bytes()).hexdigest(),
    )
    (dest / "report.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), "utf8"
    )
    print("result", stats["best"], best, len(dev), stats["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--optim", default="unprojected")
    p.add_argument("--lr", type=float, default=0.008)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--n", type=int, default=22000)
    p.add_argument("--single", action="store_true")
    p.add_argument("--seed", type=int, default=84767)
    train(p.parse_args())
