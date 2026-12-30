"""Train frame-aligned joint evidence on training data only, tune decisions separately."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench import motion_balance as model
from bench import motion_drift as drift
from bench import motion_pulse_cache as cache
from bench import motion_veto_fit as prior


def train(root, file, steps=2100):
    import torch
    from torch import nn

    from shira.optim import ShiraStep

    torch.set_num_threads(1)
    torch.manual_seed(584331)
    data = []
    w = drift.decode(drift.WEIGHTS.read_bytes())
    for i, (z, y) in enumerate(prior.read(root, "train")):
        for rate in (0, 1, 2, 3):
            stream = z[:, rate]
            cam = drift.correct(stream, w)
            x, valid = model.features(stream, cam)
            label = np.concatenate([y[..., :7], drift.sign(y[..., -2:])], -1)
            data.append((x[valid], label[valid], np.full(valid.sum(), i)))
    x, y, ids = map(np.concatenate, zip(*data, strict=True))
    del data
    mean = x.mean(0, dtype="d").astype("f")
    inv = 1 / np.maximum(x.std(0, dtype="d").astype("f"), 0.01)
    x -= mean
    x *= inv
    np.clip(x, -6, 6, out=x)
    x = torch.from_numpy(x)
    k = torch.from_numpy(y[:, :7])
    target = torch.from_numpy((y[:, 7:] + 1).astype("i8"))
    print("training", x.shape, "sessions", len(set(ids)), flush=True)
    net = nn.Sequential(
        nn.Linear(model.N, model.A),
        nn.Tanh(),
        nn.Linear(model.A, model.B),
        nn.Tanh(),
        nn.Linear(model.B, model.Y),
    )
    opt = ShiraStep(net.parameters(), lr=0.0033, weight_decay=0.0009)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00023)
    log = []
    for i in range(steps):
        j = torch.randint(len(x), (256,))
        h = net(x[j])
        key = nn.functional.binary_cross_entropy_with_logits(h[:, :7], k[j])
        angle = nn.functional.cross_entropy(
            h[:, 7:].reshape(-1, 3), target[j].reshape(-1)
        )
        loss = key + 0.4 * angle
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if i % 300 == 0 or i == steps - 1:
            log.append([i + 1, float(key.detach()), float(angle.detach())])
            print(log[-1], flush=True)
    payload = model.encode([mean, inv, *(p.detach().numpy() for p in net.parameters())])
    with file.open("xb") as f:
        f.write(payload)
    report = {
        "seed": 584331,
        "steps": steps,
        "fresh_examples": len(x),
        "loss": log,
        "model_sha256": cache.sha(payload),
    }
    file.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return payload


def sweep(root, weights):
    z, y = map(np.concatenate, zip(*prior.read(root, "dev"), strict=True))
    for rate in range(4):
        v = z[:, rate]
        p = model.read(v, weights)
        for mask in [0, 1, 2, 12, 16, 32, 64, 127, 1 | 64]:
            for high, lo in [
                (0.55, 0.30),
                (0.45, 0.2),
                (0.35, 0.15),
                (0.25, 0.1),
                (0.18, 0.08),
            ]:
                k, c = model.decide(v, p, high, lo, 0.0, mask, None)
                m = drift.scores(drift.counts(y, k, c).sum(0))
                values = [
                    m[name]
                    for name in [
                        "exact",
                        "buttons_exact",
                        "active_exact",
                        "idle_false",
                        "both_f1",
                        "triple_f1",
                        "forward_turn_f1",
                    ]
                ]
                print(
                    cache.RATES[rate],
                    mask,
                    high,
                    lo,
                    *[round(float(q), 5) for q in values],
                    flush=True,
                )
                if not mask:
                    break
        for cutoff in [0.25, 0.35, 0.45, 0.55, 0.65]:
            k, c = model.decide(v, p, parts=0, angle=cutoff)
            m = drift.scores(drift.counts(y, k, c).sum(0))
            values = [
                m[name]
                for name in [
                    "exact",
                    "active_exact",
                    "idle_false",
                    "both_f1",
                    "triple_f1",
                    "forward_turn_f1",
                    "mae_yaw",
                    "mae_pitch",
                ]
            ]
            print(
                cache.RATES[rate],
                "camera",
                cutoff,
                *[round(float(q), 5) for q in values],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--reuse", action="store_true")
    a = p.parse_args()
    model_data = a.output.read_bytes() if a.reuse else train(a.cache, a.output)
    sweep(a.cache, model.decode(model_data))
