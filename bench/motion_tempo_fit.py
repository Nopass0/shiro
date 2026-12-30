"""Train and select the 209-parameter sprint forecast on VPT demonstrations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bench import motion_imprint as net
from bench import motion_imprint_pairs as pairs
from bench import motion_tempo as tempo
from bench import motion_tempo_keys as source
from shira.optim import ShiraStep

SEEDS = (937221, 832927, 279111)
STEPS = (25, 50, 100, 150, 250)
PENALTIES = (0.0, 0.25, 0.5, 0.8, 1.0)


def accuracy(p, q):
    rate, walk = tempo.targets(q)
    return float(np.sum(walk * ((p - rate) ** 2 + rate * (1 - rate))) / walk.sum())


def design(data):
    k, _ = data
    show, later = k[:, 0], k[:, 1]
    n = tempo.targets(show)[1]
    selected = n >= tempo.MINIMUM
    return show[selected], later[selected]


def baselines(train, dev):
    k, q = train
    devk, devq = dev
    y, w = tempo.targets(q)
    p = float(np.sum(y * w) / w.sum())
    values = (1, 2, 4, 8, 16, 20, 32, 48, 64, 96, 128, 192, 256)
    priors = {}
    obs, steps = tempo.targets(devk)
    for alpha in values:
        pred = (obs * steps + alpha * p) / (steps + alpha)
        priors[alpha] = accuracy(pred, devq)
    a = np.column_stack((np.ones(len(k)), tempo.features(k))).astype(float)
    b = np.column_stack((np.ones(len(devk)), tempo.features(devk))).astype(float)
    linear = {}
    for lam in (1, 10, 100, 1000):
        reg = lam * np.eye(a.shape[1])
        reg[0, 0] = 0.01
        theta = np.linalg.solve(a.T @ (w[:, None] * a) + reg, a.T @ (w * y))
        linear[lam] = {
            "brier": accuracy(np.clip(b @ theta, 0, 1), devq),
            "coefficients": theta.tolist(),
        }
    chosen = min(linear, key=lambda k: linear[k]["brier"])
    return {
        "smoothing": int(min(priors, key=priors.get)),
        "prior": p,
        "linear": linear[chosen]["coefficients"],
        "ridge": chosen,
        "brier": [priors, {k: v["brier"] for k, v in linear.items()}],
    }


def encode(net, mean, scale):
    blocks = [mean, scale, *(p.detach().cpu().numpy() for p in net.parameters())]
    return b"TPM2" + b"".join(a.astype("<f4").tobytes() for a in blocks)


def fit(train, dev):
    x, q = train
    dx, dq = dev
    desired, w = tempo.targets(q)
    raw = tempo.features(x)
    mean = raw.mean(0)
    scale = 1 / np.maximum(0.04, raw.std(0))
    inputs = torch.from_numpy(np.clip((raw - mean) * scale, -5, 5))
    labels = torch.from_numpy(desired.astype("f"))
    weight = torch.from_numpy((w / w.mean()).astype("f"))
    votes = torch.from_numpy(raw[:, 2])
    expected, count = tempo.targets(dq)
    scores = []
    best = None
    for strength in PENALTIES:
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = nn.Sequential(
                nn.Linear(tempo.DIM, tempo.HIDDEN),
                nn.Tanh(),
                nn.Linear(tempo.HIDDEN, 1),
            )
            opt = ShiraStep(model.parameters(), lr=0.005, weight_decay=0.001)
            for i in range(1, max(STEPS) + 1):
                estimated = torch.clamp(votes + 0.25 * model(inputs)[:, 0], -0.05, 1.05)
                residual = estimated - labels
                loss = (
                    weight * ((1 - strength) * residual**2 + strength * residual.abs())
                ).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                if i not in STEPS:
                    continue
                blob = encode(model, mean, scale)
                probability = tempo.predict(dx, blob)
                brier = accuracy(probability, dq)
                mae = float(
                    np.sum(count * np.abs(expected - probability)) / count.sum()
                )
                row = {
                    "seed": seed,
                    "updates": i,
                    "l1": strength,
                    "brier": round(brier, 8),
                    "mae": round(mae, 8),
                }
                scores.append(row)
                if best is None or brier + mae < best[0]:
                    best = brier + mae, blob, row
    return best[1], best[2], scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache", type=Path, help="Existing verified cue/coach cache if present"
    )
    p.add_argument("--output", type=Path, default=tempo.WEIGHTS)
    p.add_argument("--report", type=Path, default=tempo.DEV)
    a = p.parse_args()
    if a.output.exists() or a.report.exists():
        p.error("Preserve existing weights and reports")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, dev = [source.load(part, a.cache) for part in ("train", "dev")]
    sets = design(train), design(dev)
    other = baselines(*sets)
    params = {k: other[k] for k in ("prior", "smoothing", "linear")}
    blob, best, table = fit(*sets)
    result = tempo.evaluate(dev, blob, params)
    a.output.write_bytes(blob)
    report = {
        "weights": pairs.sha(a.output),
        "optimizer": "ShiraStep, full batch, lr=.005, weight decay=.001",
        "torch": str(torch.__version__),
        "shape": [tempo.DIM, tempo.HIDDEN, 1],
        "parameters": (tempo.DIM + 1) * tempo.HIDDEN + tempo.HIDDEN + 1,
        "bytes": len(blob),
        "train_keys": source.signature(train),
        "dev_keys": source.signature(dev),
        "train_recordings": source.COHORTS["train"][0],
        "train_pairs": len(train[0]),
        "train_eligible": len(sets[0][0]),
        "best": best,
        "sweep": table,
        "selection": "Lowest development Brier + tick-weighted absolute error. Ties use first.",
        "controls": params,
        "ridge": other["ridge"],
        "control_search": other["brier"],
        "dev": result,
    }
    net.dump(a.report, report)
    print("dev", best, result["eligible_scores"], flush=True)


if __name__ == "__main__":
    main()
