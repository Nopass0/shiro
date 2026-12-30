"""Tune a post-Drift subset decision on the fixed public rehearsal split only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench import motion_drift as drift
from bench import motion_pulse_cache as cache
from bench import motion_veto as veto
from bench.motion_impulse_fit import guard

SEED = 213787
CUTS = (0.01, 0.10, 0.25, 0.45, 0.65)


def read(root, part):
    for row in cache.known(part):
        z, y = cache.load(root, row)
        yield z, y


def guarded(keys):
    return (keys & 111) | (guard(keys & 16, True).astype("u1") << 4)


def examples(z, y, w):
    c = drift.correct(z, w)
    x, mask = veto.inputs(z, c)
    keys = z["fresh"]
    k = guarded(keys)
    good = (drift.sign(c) == drift.sign(y[..., -2:])).all(-1)
    truth = y[..., :7].astype("u1") @ (1 << np.arange(7, dtype="u1"))
    options = veto.feasible(keys)
    ids = truth ^ k
    valid = (ids & 211) == 0
    valid &= (truth & 44 & ~k) == 0
    ids &= k  # If an action is missing we cannot supply it.
    target = ((ids & 12) > 0).astype("u1") + 2 * ((ids & 32) > 0).astype("u1")
    weight = np.where(valid & good, 1.0, np.where(valid, 0.42, 0.12)).astype("f")
    weight *= 1.0 + 0.65 * drift.sign(y[..., -2:]).any(-1)
    # Rows with opposite lateral movement can still teach that left is wrong.
    return x[mask], target[mask], weight[mask], options[mask]


def train(root, steps, output):
    import torch
    from torch import nn

    from shira.optim import ShiraStep

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    base = drift.decode(veto.SOURCE.read_bytes())
    batches = [
        examples(z[:, rate], y, base)
        for z, y in read(root, "train")
        for rate in [0, 1, 2, 3]
    ]
    x, t, weight, valid = map(np.concatenate, zip(*batches, strict=True))
    del batches
    mean = x.mean(0)
    inv = 1 / np.maximum(x.std(0), 0.008)
    x = torch.from_numpy(np.clip((x - mean) * inv, -6, 6))
    t = torch.from_numpy(t.astype(np.int64))
    weight = torch.from_numpy(weight)
    valid = torch.from_numpy(valid)
    assert valid[torch.arange(len(t)), t].all()
    model = nn.Sequential(
        nn.Linear(veto.N, veto.H), nn.Tanh(), nn.Linear(veto.H, veto.STATES)
    )
    opt = ShiraStep(model.parameters(), lr=0.005, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00032)
    print("examples", len(x), flush=True)
    losses = []
    for step in range(steps):
        i = torch.randint(len(x), (192,))
        s = model(x[i]).masked_fill(~valid[i], -1e4)
        loss = (
            nn.functional.cross_entropy(s, t[i], reduction="none") * weight[i]
        ).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()
        if step % 100 == 0 or step == steps - 1:
            losses.append(float(loss.detach()))
    values = [mean, inv, *(p.detach().numpy() for p in model.parameters())]
    data = veto.encode(values)
    assert np.allclose(
        veto.outputs(x[:5].numpy() / inv + mean, veto.decode(data)),
        model(x[:5]).detach().numpy(),
        atol=0.00001,
    )
    with output.open("xb") as f:
        f.write(data)
    return {
        "examples": len(x),
        "seed": SEED,
        "steps": steps,
        "loss": losses,
        "bytes": len(data),
        "hash": cache.sha(data),
    }


def metrics(y, k, c):
    d = drift.counts(y, k, c)
    n = d.sum(0)
    m = drift.scores(n)
    true = y[..., :7].astype("u1") @ (1 << np.arange(7, dtype="u1"))
    truth_turn = drift.sign(y[..., -2:]).any(-1)
    result = {
        q: round(float(m[q]), 6)
        for q in [
            "exact",
            "buttons_exact",
            "active_exact",
            "idle_false",
            "both_f1",
            "triple_f1",
        ]
    }
    result["exact_move_turn"] = int(
        (
            (k == true)
            & (k != 0)
            & truth_turn
            & (drift.sign(y[..., -2:]) == drift.sign(c)).all(-1)
        ).sum()
    )
    for name, bit in [("sprint", 32), ("lateral", 12)]:
        a = k & bit
        b = true & bit
        result[name + "_f1"] = round(
            2
            * float(((a == b) & (b != 0)).sum())
            / max(1, float((a != 0).sum() + (b != 0).sum())),
            6,
        )
        result[name + "_presses"] = int(
            (a[..., 0] != 0).sum()
            + ((a[..., 1:] != 0) & (a[..., 1:] != a[..., :-1])).sum()
        )
    return result


def development(root, output):
    z, y = map(np.concatenate, zip(*read(root, "dev"), strict=True))
    w = drift.decode(veto.SOURCE.read_bytes())
    values = veto.decode(output.read_bytes())
    report = {}
    for j, name in enumerate(cache.RATES[:4]):
        b = z[:, j]
        c = drift.correct(b, w)
        x, mask = veto.inputs(b, c)
        logits = np.zeros((*mask.shape, veto.STATES), "f")
        logits[mask] = veto.outputs(x[mask], values)
        k = guarded(b["fresh"])
        series = {"base": metrics(y, k, c)}
        for cut in CUTS:
            candidate = veto.choose(k, logits, cut)
            veto.validate(k, candidate)
            series[str(cut)] = metrics(y, candidate, c)
        report[name] = series
        print(name, *series["base"], flush=True)
        for label, t in series.items():
            print(
                label,
                *[f"{v:.5f}" if type(v) is float else v for v in t.values()],
                flush=True,
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", default=1240, type=int)
    a = parser.parse_args()
    report = {"training": train(a.cache, a.steps, a.output)}
    report["development"] = development(a.cache, a.output)
    a.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
