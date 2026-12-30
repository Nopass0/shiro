"""Fit ten tiny-action targets on rehearsal telemetry. No network or test data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bench import motion_brush as brush
from bench import motion_drift as drift
from bench import motion_pulse_cache as cache
from bench.personal_timing_report import dump
from shira.optim import ShiraStep, state_bytes

SEED = 146891
STEPS = 840
BS = 384


def rows(root, part):
    values = drift.decode(drift.WEIGHTS.read_bytes())
    for r in cache.known(part):
        z, y = cache.load(root, r)
        z = z[:, :4]
        c = drift.correct(z, values)
        yield r["episode"], z, c, np.broadcast_to(y[:, None], (*z.shape, 11))


def train(root):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    data = []
    for _, z, c, y in rows(root, "train"):
        m = brush.opportunity(z, c)
        data.append((brush.features(z, c, m), brush.labels(y[m], c[m]).astype("f")))
    x, t = map(np.concatenate, zip(*data, strict=True))
    mean = x.mean(0)
    inv = 1 / np.maximum(0.1, x.std(0))
    inp = torch.from_numpy(np.clip((x - mean) * inv, -6, 6))
    target = torch.from_numpy(t)
    net = nn.Sequential(
        nn.Linear(brush.INPUT, brush.HIDDEN),
        nn.Tanh(),
        nn.Linear(brush.HIDDEN, brush.OUTPUT),
    )
    opt = ShiraStep(net.parameters(), lr=0.004, weight_decay=0.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0003)
    trace = []
    loss = nn.BCEWithLogitsLoss()
    for i in range(STEPS):
        sample = torch.randint(len(t), (BS,))
        opt.zero_grad()
        error = loss(net(inp[sample]), target[sample])
        if i in (0, 100, 400, STEPS - 1):
            trace.append([i, round(error.detach().item(), 7)])
        error.backward()
        opt.step()
        lr.step()
    params = [w.detach().numpy() for w in net.parameters()]
    return brush.encode([mean, inv, *params]), {
        "eligible": len(x),
        "targets": t.sum(0, dtype="i8").tolist(),
        "seed": SEED,
        "updates": STEPS,
        "batch": BS,
        "parameters": sum(w.size for w in params),
        "optimizer": "ShiraStep",
        "optimizer_state_bytes": state_bytes(opt),
        "batch_loss": trace,
    }


def develop(root, weights):
    values = brush.decode(weights)
    records = list(rows(root, "dev"))
    items = [a[0] for a in records]
    z, c, t = (
        np.concatenate(group, dtype=group[0].dtype)
        for group in list(zip(*records, strict=True))[1:]
    )
    rates = {}
    for i, kind in enumerate(cache.RATES[:4]):
        a = z[:, i]
        b = c[:, i]
        masks = brush.decisions(a, b, values)
        rates[kind] = brush.stats(a, t[:, i], b, masks)
    return {"episodes": items, "rates": rates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    weights, training = train(args.cache)
    result = develop(args.cache, weights)
    result["training"] = training
    result["training_episodes"] = cache.TRAIN
    result["weights"] = cache.sha(weights)
    result["split"] = (
        "Development only, known clips. No labels are available to the filter."
    )
    result["search"] = (
        "Selected after rehearsals on 6 dev and 5 other known dev recordings. Explored 6 networks with 11 to 141 inputs, 12 to 40 hidden units and 520 to 1260 steps. Ten jointly supervised probabilities. Kept the second configuration with fixed step, total and prefix constraints."
    )
    with args.out.open("xb") as f:
        f.write(weights)
    dump(args.report, result)
    print(training, flush=True)


if __name__ == "__main__":
    main()
