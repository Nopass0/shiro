"""Causal transition-aware refinement. Test is excluded from fitting and tuning."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bench.motion_eval import apply, dump, load, output, tune
from bench.train_motion import batch_data, chunks, episodes, fit_step, metric
from shira.motion import BINS, MOTOR, ROLL, decode
from shira.optim import optimizer, state_bytes


@dataclass(frozen=True)
class Criterion:
    edge: float = 0
    quiet: float = 0
    ahead: float = 0
    pair: float = 0

    def __call__(self, z, labels):
        # Lateral look is an exclusive event with its own log-odds.
        yaw = z[..., 9 + BINS : MOTOR]
        left = torch.logsumexp(yaw[..., :5], -1) - torch.logsumexp(yaw[..., 5:], -1)
        right = torch.logsumexp(yaw[..., 10:], -1) - torch.logsumexp(yaw[..., :10], -1)
        v = torch.stack((z[..., 0], z[..., 4], left, right), -1)
        truth = torch.stack(
            (
                labels[..., 0],
                labels[..., 4],
                labels[..., -1] <= -0.75,
                labels[..., -1] >= 0.75,
            ),
            -1,
        )
        d = truth.diff(dim=1)
        dv = v.diff(dim=1)
        change = d.abs()
        # Class weighting offsets the much lower frequency of keyboard changes.
        w = change.new_tensor([6.0, 6.0, 1.0, 1.0])
        loss = v.sum() * 0
        if self.edge:
            y = truth[:, 1:]
            a = F.softplus((1 - 2 * y) * v[:, 1:] + 0.35)
            b = F.softplus((1 - 2 * truth[:, :-1]) * v[:, :-1] + 0.35)
            loss = loss + self.edge * (w * change * (a + b) * 0.5).mean()
        if self.quiet:
            # Penalise accidental boundary crossings during an unchanged label.
            p = torch.sigmoid(1.8 * v)
            loss = loss + self.quiet * ((1 - change) * p.diff(dim=1).square()).mean()
        if self.ahead:
            future = F.binary_cross_entropy_with_logits(
                v[:, :-1], truth[:, 1:], reduction="none"
            )
            loss = loss + self.ahead * (future * (1 + truth[:, 1:])).mean()
        if self.pair:
            loss = loss + self.pair * (w * change * F.softplus(1 - d * dv)).mean()
        return loss


def events(k, a):
    return np.stack(
        (k[:, 0] > 0.5, k[:, 4] > 0.5, a[:, 1] <= -0.75, a[:, 1] >= 0.75), -1
    )


def match(p, g, margin):
    """Maximum one-to-one matching of two ordered point sets in symmetric windows."""
    if margin < 0:
        raise ValueError("negative tolerance")
    i = j = hit = 0
    while i < len(p) and j < len(g):
        if p[i] < g[j] - margin:
            i += 1
        elif g[j] < p[i] - margin:
            j += 1
        else:
            i += 1
            j += 1
            hit += 1
    return hit


def edge_counts(p, g, begins):
    # Flattening to batches is fine only if no change crosses a boundary.
    def starts(a):
        b = a.copy()
        b[0] = False
        b[1:] &= ~a[:-1]
        b[begins] = False
        return b

    pe, ge = starts(p), starts(g)
    out = np.zeros((3, 4, 3), np.int64)
    out[:, :, 1] = pe.sum(0)
    out[:, :, 2] = ge.sum(0)
    out[0, :, 0] = (pe & ge).sum(0)
    for i, j in zip(begins, [*begins[1:], len(p)], strict=True):
        for axis in range(4):
            P, G = (np.flatnonzero(u[i:j, axis]) for u in (pe, ge))
            for radius in (1, 2):
                out[radius, axis, 0] += match(P, G, radius)
    return out


def ratios(c):
    return c[..., 0] * 2 / np.maximum(1, c[..., 1] + c[..., 2])


def rounded(t):
    return float(np.round(t, 6))


def stats(y, k, a, begins):
    m = metric(y, k, a, 0.5)
    p = events(k, a)
    g = events(y, y[:, 9:])
    c = edge_counts(p, g, begins)
    idle = ~g.any(-1)
    rest = [int((idle & p.any(-1)).sum()), int(idle.sum())]
    rate = rest[0] / max(1, rest[1])
    macro = [
        metric(y[i:j], k[i:j], a[i:j], 0.5)["forward_jump_turn"][0]
        for i, j in zip(begins, [*begins[1:], len(y)], strict=True)
    ]
    onset = ratios(c)
    # Fixed before trying refinements. Do not reward a controller that oscillates.
    objective = (
        m["score"]
        + 0.12 * np.mean(macro)
        + 0.18 * onset[0].mean()
        + 0.12 * onset[1].mean()
        - 0.22 * rate
    )
    return {
        "frames": len(y),
        "movement": m["move"],
        "w": m["keys"]["forward"][0],
        "jump": m["keys"]["jump"][0],
        "yaw": m["yaw"][0],
        "double": m["forward_turn"][0],
        "triple": m["forward_jump_turn"][0],
        "macro": rounded(np.mean(macro)),
        "mae": m["look_mae"],
        "rising": onset.round(6).tolist(),
        "rising_counts": c.tolist(),
        "idle_counts": rest,
        "idle": rounded(rate),
        "score": m["score"],
        "objective": rounded(objective),
    }


def summarize(net, dev, decision=None):
    all_y = []
    all_z = []
    starts = [0]
    net.eval()
    for _, x, y in dev:
        all_z.append(output(net, x))
        all_y.append(y)
        starts.append(starts[-1] + len(y))
    y = np.concatenate(all_y)
    k, a = decode(np.concatenate(all_z))[:2]
    decision = tune(y, k, a) if decision is None else decision
    k, a = apply(k, a, decision)
    k[starts[:-1], :7] = 0
    a[starts[:-1]] = 0
    return {"decision": decision, **stats(y, k, a, starts[:-1])}


def save(net, decision, path):
    np.savez(
        path / "motion.npz",
        config=np.asarray(net.config, np.int32),
        **{k: v.numpy() for k, v in net.state_dict().items()},
    )
    (path / "motion.bin").write_bytes(dump(net, decision))


def jitter(starts, targets, rng):
    # Last HORIZON labels cannot be used as complete future plans. Zero mask
    # therefore certifies a boundary and protects the last block of a clip.
    shifted = starts.copy()
    valid = targets[starts + ROLL - 1, -1] > 0
    shifted[valid] += rng.integers(0, 11, size=int(valid.sum()))
    return shifted


def fit(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(a.seed)
    net = load(a.weights)
    X, Y, T, starts, ids = batch_data(a.source, "train", a.limit)
    dev = list(episodes(a.source, "dev"))
    if not dev or set(ids).intersection(r[0]["episode"] for r in dev):
        raise ValueError("no validation data or leaked episode")
    opt = optimizer(a.optimizer, net.parameters(), a.lr)
    cost = Criterion(a.edge, a.quiet, a.ahead, a.pair)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "seed": a.seed,
        "lr": a.lr,
        "batch": a.batch,
        "epochs": a.epochs,
        "optimizer": a.optimizer,
        "criterion": asdict(cost),
        "forecast": 0.65,
        "coupled": 0.25,
        "init_sha256": hashlib.sha256(a.weights.read_bytes()).hexdigest(),
        "train": ids,
        "dev": [r[0]["episode"] for r in dev],
        "frames": len(X),
        "history": [],
    }
    best = -np.inf
    for epoch in range(a.epochs + 1):
        t = time.perf_counter()
        training = []
        if epoch:
            net.train()
            start = rng.permutation(jitter(starts, T, rng))
            lr = a.lr * (
                0.15
                + 0.85 * np.cos(0.5 * np.pi * (epoch - 1) / max(1, a.epochs - 1)) ** 2
            )
            for g in opt.param_groups:
                g["lr"] = lr
            for batch in chunks(start, a.batch):
                idx = batch[:, None] + np.arange(ROLL)
                training.append(
                    fit_step(
                        net,
                        opt,
                        (X[idx], Y[idx], T[idx]),
                        0.65,
                        rng.random() < 0.5,
                        0.25,
                        cost,
                    )
                )
        m = summarize(net, dev)
        row = {
            "epoch": epoch,
            "seconds": rounded(time.perf_counter() - t),
            "loss": rounded(np.mean(training)) if training else None,
            **m,
        }
        result["history"].append(row)
        result["optimizer_bytes"] = state_bytes(opt)
        if row["objective"] > best:
            best = row["objective"]
            result["best"] = epoch
            save(net, m["decision"], out)
        print(
            out.name,
            epoch,
            *[
                row[x]
                for x in (
                    "seconds",
                    "w",
                    "jump",
                    "yaw",
                    "double",
                    "triple",
                    "macro",
                    "idle",
                    "objective",
                )
            ],
            np.round(np.mean(m["rising"], -1), 4),
            flush=True,
        )
        (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=Path("models/motion.npz"))
    p.add_argument("--source", type=Path, default=Path("data/cache/motion"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--seed", type=int, default=27188)
    p.add_argument("--batch", type=int, default=80)
    p.add_argument(
        "--optimizer", choices=("shira", "adamw", "unprojected"), default="shira"
    )
    p.add_argument("--lr", type=float, default=0.00072)
    for key in ("edge", "pair", "quiet", "ahead"):
        p.add_argument("--" + key, type=float, default=0)
    return p.parse_args()


if __name__ == "__main__":
    fit(parse())
