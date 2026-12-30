"""Train causal angular corrections on 21 fixed training episodes.

Condition the loss on observed RGB proposals. The world does not evolve with
the policy in replay; these are imitation losses, not game success objectives.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bench import motion_drift as drift
from bench import motion_pulse_cache as cache
from bench.motion_impulse_fit import guard
from bench.personal_timing_report import dump
from shira.optim import ShiraStep, state_bytes

SEED = 61500
STEPS = 640
# Error of signed angular sums over these horizons, in client ticks.
WIDTH = (1, 5, 10, 40, 160)
ABLATIONS = (
    (0.25, 0.24, 0.21, 0.25, 0.05),
    (0.12, 0.17, 0.27, 0.36, 0.08),
    (0.08, 0.14, 0.20, 0.51, 0.07),
    (0.07, 0.05, 0.26, 0.37, 0.25),
    (0.73, 0.13, 0.05, 0.06, 0.03),
)
CONFIGS = [
    (h, feedback, soften)
    for h in ABLATIONS
    for feedback, soften in ((False, False), (True, False), (True, True))
]
# Exploratory selection. No unseen split enters this program.
CHOSEN = 7
METHODS = ("fresh", "slower", "drift")


def read(root, part):
    segments = [cache.load(root, row) for row in cache.known(part)]
    z, y = map(np.concatenate, zip(*segments))
    return z[:, :4], y


def corpus(root):
    z, y = read(root, "train")
    chunks = [drift.features(z[i : i + 48]) for i in range(0, len(z), 48)]
    x, v = map(np.concatenate, zip(*chunks))
    del chunks
    c = z["camera"].astype("f")
    k = drift.bits(z["fresh"])
    t = np.broadcast_to(y[:, None, :, -2:], c.shape).copy()
    print(len(z), "windows", v.sum(), "correction opportunities", flush=True)
    return [s.reshape(-1, *s.shape[2:]) for s in (x, v, c, t, k)]


def objective(d, mask, horizon):
    """O(batch x horizons x duration) using prefix differences.

    Coordinates and time axes are averaged independently. Missing frames have
    zero angular output; their error remains in each overlapping interval.
    """
    err = d.abs().mean(1) * horizon[0]
    scale = 1 / (mask.float().mean(1) + 0.1)
    sums = nn.functional.pad(d.cumsum(1), (0, 0, 1, 0))
    for w, h in zip(horizon[1:], WIDTH[1:], strict=True):
        err = err + (sums[:, h:] - sums[:, :-h]).abs().mean(1) * (w / h**0.76)
    return (err.mean(-1) * scale).mean()


def train(examples, cfg):
    horizon, feedback, soften = CONFIGS[cfg]
    torch.manual_seed(SEED)
    x, v, c, t, k = examples
    mean = x[v].mean(0)
    inv = 1 / np.maximum(0.1, x[v].std(0))
    inp = torch.from_numpy(np.clip((x - mean) * inv, -6, 6))
    a = torch.from_numpy(c)
    y = torch.from_numpy(t)
    active = torch.from_numpy(v)
    direction = drift.sign(t[..., 0])
    goal = torch.from_numpy(
        np.stack([np.sign(c[..., 0]) * direction == 1, direction == 0], -1).astype("f")
    )
    quiet = torch.from_numpy((k == 0).all(-1) & (abs(c[..., 1]) < 0.75))
    dt = torch.from_numpy(x[..., -1])
    boundary = (0.5 - 0.25 * quiet.float()) * torch.clamp(dt, min=1) ** (-0.34)
    net = nn.Sequential(
        nn.Linear(drift.INPUTS, drift.HIDDEN),
        nn.Tanh(),
        nn.Linear(drift.HIDDEN, drift.OUTPUTS),
    )
    opt = ShiraStep(net.parameters(), lr=0.005, weight_decay=0.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00035)
    trace = []
    for s in range(STEPS):
        i = torch.randint(len(x), (18,))
        opt.zero_grad()
        mask = active[i]
        u = a[i]
        out = net(inp[i])
        low = 0.751 * (u.abs() >= 0.75)
        high = u.abs()
        prop = low + torch.sigmoid(out[..., :2]) * (high - low)
        ratio = torch.sigmoid(out[..., 2]) - boundary[i] * torch.sigmoid(out[..., 3])
        accept = (
            torch.sigmoid(ratio * (5 + 15 * s / STEPS))
            if feedback
            else (ratio > 0).float()
        )
        neutral = (0.55 * prop[..., 0]).clamp_max(0.72) if soften else 0
        pitch = torch.where(
            high[..., 0] >= 0.75,
            prop[..., 0] * accept + (1 - accept) * neutral,
            prop[..., 0],
        )
        z = u.sign() * torch.stack([pitch, prop[..., 1]], -1)
        risk = objective(z - y[i], mask, horizon)
        bce = nn.functional.binary_cross_entropy_with_logits(
            out[..., 2:], goal[i], reduction="none"
        )
        ce = (bce.mean(-1) * mask).sum() / mask.sum().clamp_min(1)
        loss = risk + 1.8 * ce
        if s in (0, 150, 320, STEPS - 1):
            trace.append(
                [s, round(float(loss.detach()), 7), round(float(ce.detach()), 7)]
            )
        loss.backward()
        opt.step()
        lr.step()
    params = [p.detach().numpy() for p in net.parameters()]
    return [mean, inv, *params], {
        "config": cfg,
        "horizons": WIDTH,
        "weights": horizon,
        "smooth_training": feedback,
        "weak_instead_of_zero": soften,
        "loss_and_bce": trace,
        "optimizer_state_bytes": state_bytes(opt),
        "parameters": sum(a.size for a in params),
    }


def guarded(z):
    b = z["fresh"]
    return (b & 111) | (guard(b & 16, True).astype("u1") << 4)


def diagnostics(z, y, values, soften=False, calibration=0):
    result = {}
    for i, name in enumerate(cache.RATES[:4]):
        sample = z[:, i]
        c = sample["camera"].astype("f")
        after = drift.correct(sample, values, soften=soften, calibration=calibration)
        drift.validate(c, after)
        methods = (c, drift.slower(c, sample["age"]), after)
        keys = guarded(sample)
        result[name] = {
            m: drift.summary(drift.counts(y, keys, d))
            for m, d in zip(METHODS, methods, strict=True)
        }
    return result


def compare(diag):
    keys = (
        "exact",
        "active_exact",
        "pitch_f1",
        "idle_false",
        "mae_pitch",
        "mae_yaw",
        "drift_10_pitch",
        "drift_10_yaw",
        "drift_40_pitch",
        "drift_40_yaw",
        "drift_160_pitch",
        "drift_160_yaw",
    )
    return {
        name: [
            round(d["drift"]["scores"][k] - d["fresh"]["scores"][k], 7) for k in keys
        ]
        for name, d in diag.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument(
        "--sweep", action="store_true", help="Re-run the 15-way development study"
    )
    args = p.parse_args()
    if args.weights.exists() or args.report.exists():
        p.error("Use fresh paths")
    torch.set_num_threads(1)
    examples = corpus(args.cache)
    dev = read(args.cache, "dev")
    runs = []
    for j in range(len(CONFIGS)) if args.sweep else [CHOSEN]:
        v, log = train(examples, j)
        score = diagnostics(*dev, v, CONFIGS[j][2])
        log["delta"] = compare(score)
        runs.append(log)
        print(j, log["delta"]["20"], flush=True)
        if j == CHOSEN:
            chosen = drift.encode(v)
            headline = score
    report = {
        "timing_jar": cache.TIMING,
        "seed": SEED,
        "optimizer": "ShiraStep",
        "steps": STEPS,
        "episodes": list(cache.TRAIN),
        "development": list(cache.DEV),
        "windows": len(examples[0]) // 4,
        "actual_ticks": len(examples[0]) // 4 * drift.TICKS,
        "observations": int(examples[1].sum()),
        "weight_bytes": len(chosen),
        "weights": cache.sha(chosen),
        "selected": CHOSEN,
        "selection": "Exploratory, after per-tick calibration and angle-only pilots. Favored lower error at short and long horizons without losing active-frame matches.",
        "delta_columns": [
            "exact",
            "active_exact",
            "pitch_f1",
            "idle_false",
            "mae_pitch",
            "mae_yaw",
            "drift_10_pitch",
            "drift_10_yaw",
            "drift_40_pitch",
            "drift_40_yaw",
            "drift_160_pitch",
            "drift_160_yaw",
        ],
        "jvm_compatible": not CONFIGS[CHOSEN][2],
        "runs": runs,
        "rates": headline,
    }
    with args.weights.open("xb") as f:
        f.write(chosen)
    dump(args.report, report)


if __name__ == "__main__":
    main()
