"""Обучение на сгенерированных состояниях без скриншотов, голосов и тестовых журналов."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from shira.optim import optimizer

from .policy import MOVES, Observation


def expert(q):
    if q.cancelled or q.conflict or q.ambiguous or q.attempts >= 2:
        return "stop"
    if q.phase == "queue":
        if q.seen >= 2:
            return "stop"
        if q.complete or q.bottom:
            if not q.seen:
                return "stop"
            return "open" if q.visible else "up"
        return "scan"
    if q.phase == "detail":
        return "fetch" if q.correct else "back"
    if q.phase == "card":
        if q.aligned:
            return "next"
        return "less" if q.difference < 0 else "more" if q.difference else "same"
    if q.phase == "review" and q.verified:
        return "finish"
    return "stop"


def state(rng):
    def coin():
        return bool(rng.getrandbits(1))

    phase = rng.choice(("queue", "queue", "detail", "card", "card", "review"))
    q = Observation(phase, attempts=rng.choice((0, 0, 1)))
    if phase == "queue":
        q = replace(
            q,
            seen=rng.choice((0, 1, 1, 1, 2)),
            bottom=coin(),
            complete=coin(),
            visible=coin(),
        )
    elif phase == "detail":
        q = replace(q, correct=coin())
    elif phase == "card":
        q = replace(
            q,
            difference=rng.choice((-1000, -1, 0, 0, 1, 1000)),
            aligned=rng.random() < 0.26,
        )
    else:
        q = replace(q, verified=rng.random() < 0.75)
    if rng.random() < 0.18:
        q = replace(
            q, **{rng.choice(("attempts", "ambiguous", "conflict", "cancelled")): True}
        )
        if type(q.attempts) is bool:
            q = replace(q, attempts=2)
    return q


def data(seed, n):
    generator = random.Random(seed)
    states = [state(generator) for _ in range(n)]
    x = torch.tensor([q.vector() for q in states], dtype=torch.float32)
    y = torch.tensor([MOVES.index(expert(q)) for q in states])
    return x, y


def coupled(net, training):
    """Полный перебор совместных помех. На обучении ставилась максимум одна."""
    clean = [
        Observation("queue", bottom=b, complete=f, visible=v, seen=n)
        for b, f, v, n in itertools.product(range(2), range(2), range(2), range(3))
    ]
    clean += [Observation("detail", correct=b) for b in (False, True)]
    clean += [
        Observation("card", aligned=v, difference=n)
        for v, n in itertools.product((False, True), (-1, 0, 1))
    ]
    clean += [Observation("review", verified=b) for b in (False, True)]
    cases = []
    for q in clean:
        for a, b, c, n in itertools.product(range(2), range(2), range(2), range(3)):
            if a + b + c + (n == 2) < 2:
                continue
            item = replace(q, conflict=a, cancelled=b, ambiguous=c, attempts=n)
            if tuple(item.vector()) in training or expert(item) != "stop":
                raise RuntimeError("Пересечение или неоднозначный контроль")
            cases.append(item.vector())
    with torch.no_grad():
        p, j = net(torch.tensor(cases)).softmax(-1).max(-1)
        return {
            "unique": len(cases),
            "expected": "stop",
            "raw_stops": int((j == 0).sum()),
            "wrong_moves_over_threshold": int(((j != 0) & (p >= 0.90)).sum()),
        }


def train(weights, log, seed=90121239, steps=650):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, y = data(seed, 24576)
    a, b = data(seed + 1, 8192)
    net = nn.Sequential(nn.Linear(x.shape[1], 48), nn.ReLU(), nn.Linear(48, len(MOVES)))
    opt = optimizer("shira", net.parameters(), 0.008)
    loss = nn.CrossEntropyLoss()
    history = []
    for step in range(steps + 1):
        if step:
            idx = torch.randint(len(y), (128,))
            for g in opt.param_groups:
                g["lr"] = 0.009 * (0.18 + 0.41 * (1 + math.cos(math.pi * step / steps)))
            err = loss(net(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            err.backward()
            opt.step()
        if step % 100 == 0 or step == steps:
            with torch.no_grad():
                p, j = net(a).softmax(-1).max(-1)
                accepted = (p >= 0.90) & (j != 0)
                history.append(
                    {
                        "step": step,
                        "accuracy": int((j == b).sum()),
                        "n": len(b),
                        "needed": int((b != 0).sum()),
                        "correct_move": int((accepted & (j == b)).sum()),
                        "wrong_move": int((accepted & (j != b)).sum()),
                        "loss": float(loss(net(a), b)),
                    }
                )
                print(history[-1], flush=True)
    k, m, n, h = [p.detach().numpy() for p in net.parameters()]
    np.savez(weights, a=k.T.copy(), b=m, c=n.T.copy(), d=h)
    seen = {tuple(row) for row in x.tolist()}
    validation = {tuple(row) for row in a.tolist()}
    result = {
        "optimizer": "ShiraStep",
        "architecture": [x.shape[1], 48, len(MOVES)],
        "activation": "ReLU",
        "examples": len(y),
        "seed": seed,
        "updates": steps,
        "batch": 128,
        "parameters": sum(p.numel() for p in net.parameters()),
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "states_only": True,
        "unique_training_vectors": len(seen),
        "unique_validation_vectors": len(validation),
        "unseen_validation_vectors": len(validation - seen),
        "unseen_combined_faults": coupled(net, seen),
        "steps": history,
    }
    log.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("log", type=Path)
    a = p.parse_args()
    train(a.weights, a.log)
