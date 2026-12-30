"""Связь «строка × столбец». Источник обучения — случайные прямоугольники."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from integrations.office.receipt_grid import Intersections, Site
from shira.optim import optimizer

SEED = 62411603


def sample(rng, *, wide=False):
    n = rng.randrange(3 if not wide else 4, 10 if not wide else 12)
    # Независимо выровненные текстовые заголовки и числовые значения.
    pos = rng.uniform(1, 400)
    header = []
    row = []
    fields = tuple(range(n))
    wanted, code = rng.sample(fields, 2)
    at = rng.randint(0, 100)
    on = at + rng.randint(45, 634)
    hole = rng.randrange(6) == 0
    m = rng.randrange(7)
    for j in fields:
        w = rng.uniform(78, 235) if not wide else rng.uniform(90, 345)
        padding = rng.uniform(4, 19)
        for target, y, is_header in [(header, at, True), (row, on, False)]:
            height = rng.uniform(14, 25)
            minimum = 18 if is_header else 51
            t = rng.uniform(minimum, min(w - 2 * padding, 152))
            offset = rng.uniform(-2.7, 2.7)
            align = rng.choice(
                [0, 0.5, 1] if not wide else [0, 0.05, 0.37, 0.6, 0.95, 1]
            )
            x = pos + padding + align * (w - 2 * padding - t)
            target.append(
                tuple(
                    round(a)
                    for a in (
                        x,
                        y + offset - height / 2,
                        x + t,
                        y + offset + height / 2,
                    )
                )
            )
        pos += w
    boxes = []
    for j in fields:
        if j in (code, wanted) or rng.random() > (0.1 if m == 0 else 0):
            boxes.append(header[j])
        if j == wanted:
            if not hole:
                boxes.append(row[j])
        elif j == code or rng.random() > (0.2 if m < 3 else 0.035):
            boxes.append(row[j])
    site = Site.make(boxes, header[wanted], row[code])
    return site, (row[wanted] if not hole else None)


def generate(seed, count, wide=False):
    rng = random.Random(seed)
    while count:
        s, wanted = sample(rng, wide=wide)
        if s and (wanted is None or wanted in s.choices):
            yield s, wanted
            count -= 1


def vectors(pairs):
    x, y = [], []
    for site, expected in pairs:
        x.extend(site.vectors())
        y.extend(b == expected for b in site.choices)
    return torch.from_numpy(np.array(x, "f")), torch.tensor(y, dtype=torch.float32)


def evaluate(net, seed, count, wide=False):
    result = {"n": count, "seed": seed, "wide": wide, "missing": 0}
    keys = ["ordered", "center", "intersection", "learned", "both"]
    for k in keys:
        result[k] = {"correct": 0, "moved_on_missing": 0, "wrong": 0, "stopped": 0}
    for site, expected in generate(seed, count, wide):
        result["missing"] += expected is None
        order = site.ordered()
        center = site.centered()
        selected = net.choose(site)
        cases = (
            order,
            center,
            order if order == center else None,
            selected,
            selected if selected == order else None,
        )
        for name, box in zip(keys, cases, strict=True):
            if box is None:
                result[name]["stopped"] += 1
            elif expected is None:
                result[name]["moved_on_missing"] += 1
            elif box == expected:
                result[name]["correct"] += 1
            else:
                result[name]["wrong"] += 1
    return result


def train(weights, report, *, seed=SEED, steps=1850, count=22000):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, y = vectors(generate(seed, count))
    xx, yy = vectors(generate(seed + 1, 3200))
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, 1))
    opt = optimizer("shira", net.parameters(), 0.005)
    error = nn.BCEWithLogitsLoss()
    history = []
    for i in range(steps + 1):
        if i:
            ids = torch.randint(len(x), (256,))
            opt.zero_grad(set_to_none=True)
            value = error(net(x[ids]).view(-1), y[ids])
            value.backward()
            opt.step()
        if i in (0, 1, 25, 100, 300, 600, 1000, 1400, steps):
            with torch.no_grad():
                output = net(xx).view(-1)
                p = output.sigmoid()
                accepted = p >= 0.998
                history.append(
                    {
                        "step": i,
                        "loss": float(error(output, yy)),
                        "n": len(yy),
                        "positive": int(yy.sum()),
                        "accepted": int(accepted.sum()),
                        "wrong": int((accepted & (yy == 0)).sum()),
                    }
                )
                print(history[-1], flush=True)
    a, b, c, d = [p.detach().numpy() for p in net.parameters()]
    np.savez(weights, a=a.T.copy(), b=b, c=c.T.copy(), d=d)
    reader = Intersections(weights)
    pages = [evaluate(reader, seed + 2, 6200), evaluate(reader, seed + 3, 6200, True)]
    packet = {
        "seed": seed,
        "source": "Synthetic rectangles only",
        "optimizer": "ShiraStep",
        "lr": 0.005,
        "updates": steps,
        "batch": 256,
        "train_size": count,
        "train_candidates": len(y),
        "validation_sites": 3200,
        "architecture": [x.shape[1], 32, 1],
        "activation": "ReLU",
        "loss": "BCEWithLogits",
        "parameters": sum(p.numel() for p in net.parameters()),
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "validation_candidates": history,
        "test_sites": pages,
    }
    report.write_text(json.dumps(packet, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("report", type=Path)
    options = parser.parse_args()
    train(options.weights, options.report)
