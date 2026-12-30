"""Rank candidate marks with a nonnegative combination of shape differences."""

from __future__ import annotations

import json
from hashlib import sha256

import numpy as np
import torch
from torch import nn

from shira.optim import optimizer

from .exemplar_fit import OUT, argbest, join, measure, ranks


def differences(x):
    return np.column_stack(
        (
            (1 - x[:, 0]).clip(min=0),
            (1 - x[:, 1]).clip(min=0),
            (1 - x[:, 2]).clip(min=0),
            x[:, 3:8],
            x[:, 10:14],
            (1 - x[:, 14]).clip(min=0),
            (1 - x[:, 15]).clip(min=0),
            (1 - x[:, 16]).clip(min=0),
            (1 - x[:, 22]).clip(min=0),
            x[:, 23:25],
            (1 - x[:, 25]).clip(min=0),
            x[:, 26:28],
            (1 - x[:, 28]).clip(min=0),
            x[:, 29:31],
            x[:, 31] + x[:, 32],
            np.minimum(x[:, 31], x[:, 32]),
            x[:, 35],
            np.sqrt(x[:, 24] * x[:, 27]),
            np.sqrt(x[:, 24] * x[:, 30]),
            np.sqrt(x[:, 27] * x[:, 30]),
            np.minimum(x[:, 24], x[:, 27]),
            np.minimum(x[:, 22] * -1 + 1, x[:, 25] * -1 + 1).clip(min=0),
        )
    ).astype("f")


def rank_table(b, metric):
    # Multiple proposals can be inside one control. Use the closest
    # foreground match as a positive witness for the final click location.
    ix = b["ix"]
    good = b["goal"]
    n = len(b["status"])
    pos, _ = argbest(np.where(good, metric, -np.inf), ix, n)
    neg = np.lexsort((-metric, ix))
    neg = neg[~good[neg]]
    lead = np.flatnonzero(np.r_[True, np.diff(ix[neg]) != 0])
    rank = np.arange(len(neg)) - np.repeat(lead, np.diff(np.r_[lead, len(neg)]))
    count = 12
    keep = rank < count
    candidates = np.full((n, count), len(ix), np.int64)
    candidates[ix[neg[keep]], rank[keep]] = neg[keep]
    rows = b["valid"] & (pos < len(ix)) & (candidates[:, 0] != len(ix))
    return np.c_[pos[rows], candidates[rows]]


def learn(b, method, scale, shrink, steps, seed):
    torch.manual_seed(seed)
    x = differences(b["features"])
    standard = np.quantile(x, 0.74, axis=0).clip(0.05, 4.0).astype("f")
    d = torch.from_numpy(np.r_[x / standard, np.full((1, x.shape[1]), 500, dtype="f")])
    indices = rank_table(b, -np.mean(x / standard, axis=1))
    g = torch.Generator().manual_seed(seed + 29)
    logits = nn.Parameter(torch.zeros(x.shape[1]))
    opt = optimizer(method, [logits], 0.025 if method == "shira" else 0.044)
    for step in range(steps):
        rows = torch.randint(len(indices), size=(192,), generator=g)
        z = d[indices[rows]]
        w = logits.softmax(0)
        cost = z @ w
        gap = cost[:, 1:] - cost[:, :1]
        loss = (
            torch.nn.functional.softplus(1.6 - scale * gap.min(1).values).mean()
            + 0.31 * torch.logsumexp(-scale * (cost - cost[:, :1]), 1).mean()
            + shrink * w.square().sum()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == steps // 2:
            weights = logits.detach().softmax(0).numpy() / standard
            indices = rank_table(b, -x @ weights)
    original = logits.detach().softmax(0).numpy() / standard
    return original, len(indices)


def rank_thresholds(b, r):
    # A duplicated glyph must not get a unique-match indicator. The
    # permission to press F10 is never part of this score.
    m = r["census"] & r["take"]
    act = m & r["direct"] & r["match"]
    ok = b["valid"] & b["single_ok"]
    # Exact and approximate thresholds are separate. A direct match
    # needs a close *localized* candidate plus a distant competitor.
    floor = np.r_[-np.inf, np.unique(np.round(r["top"][act], 3))]
    floor = np.unique(
        np.r_[floor[np.isfinite(floor)], [-1.0, -0.3, -0.2, -0.1, -0.04, -0.01]]
    )
    guard = np.linspace(-0.9, -0.01, 179)
    gap = np.array([0.0, 0.025, 0.05, 0.1, 0.15, 0.2])
    best = None
    for value in floor:
        aim = act & (r["top"] >= value)
        bad = aim & ~ok
        for delta in gap:
            use = aim & (r["margin"] >= delta)
            negative = bad & (r["margin"] >= delta)
            cap = r["alt"][negative].min(initial=0.0)
            cut = guard[guard <= cap - 0.01]
            if not len(cut):
                continue
            cut = cut[-1]
            count = int((use & (r["alt"] < cut) & ok).sum())
            row = (count, value, -cut, delta)
            if best is None or row > best:
                best = row
    # Reserve a small buffer against single-case threshold fits.
    hit, low, neg, delta = best
    advice = m & ~r["direct"]
    good = r["good"] & b["valid"]
    bad = advice & ~good
    g = np.arange(0.005, 0.55, 0.005)
    best_hint = None
    for v in np.linspace(-0.6, -0.02, 100):
        include = advice & (r["top"] >= v)
        ok = include & good
        err = include & bad
        yes = (r["margin"][ok, None] >= g).sum(0)
        no = (r["margin"][err, None] >= g).sum(0)
        utility = np.where(no <= 0.02 * (yes + no), yes - 8 * no, -1000)
        j = utility.argmax()
        row = (int(utility[j]), int(yes[j]), int(no[j]), float(v), float(g[j]))
        if best_hint is None or row > best_hint:
            best_hint = row
    utility, hh, hf, hf0, hg = best_hint
    return {
        "merit": 3 * hit + utility,
        "confirmed": hit,
        "hints": hh,
        "wrong_hints": hf,
        "direct": float(np.float32(-neg)),
        "floor": float(np.float32(low)),
        "gap": float(np.float32(delta)),
        "suggest": float(np.float32(hf0)),
        "slide": float(np.float32(hg)),
    }


def infer(w, b):
    return -(differences(b["features"]) @ w)


def manual_weights():
    # Fine contrast, downsampled contrast, symmetric expansion, area difference.
    w = np.zeros(32, np.float32)
    w[[1, 15, 26, 27]] = [0.11, 0.14, 0.20, 0.55]
    return w


def run():
    torch.set_num_threads(1)
    train = join("train")
    dev = join("dev")
    attempts = []
    for method in ("shira", "adamw"):
        for scale, l2 in (
            (12, 0.02),
            (28, 0.04),
            (56, 0.095),
            (46, 0.35),
            (6, 0.02),
            (8, 0.04),
            (16, 0.11),
        ):
            weights, n = learn(train, method, scale, l2, 1050, 72439)
            zz = infer(weights, dev)
            r = ranks(dev, zz)
            rule = rank_thresholds(dev, r)
            row = {
                "method": method,
                "scale": scale,
                "l2": l2,
                "train_count": n,
                "rule": rule,
                "first_correct": int((r["good"] & dev["valid"]).sum()),
            }
            attempts.append((row, weights))
            print(method, scale, row["first_correct"], rule, flush=True)
    # The coefficients are comparable after normalizing by a common
    # quantile of the negatives in train. Try a bounded prior vs no prior.
    prior = manual_weights()
    prior_std = float(np.quantile(-infer(prior, train), 0.74))
    mixtures = []
    for config, w in attempts:
        if config["scale"] not in (6, 8, 12, 16):
            continue
        alpha = float(np.quantile(-infer(w, train), 0.74)) / prior_std
        for beta in (0.25, 0.50, 0.75):
            combo = (1 - beta) * w + beta * alpha * prior
            combo = combo.astype("f")
            r = ranks(dev, infer(combo, dev))
            rule = rank_thresholds(dev, r)
            mixtures.append(
                (
                    {
                        **config,
                        "rule": rule,
                        "prior": beta,
                        "first_correct": int((r["good"] & dev["valid"]).sum()),
                    },
                    combo,
                )
            )
    attempts.extend(mixtures)
    best, w = max(attempts, key=lambda e: e[0]["rule"]["merit"])

    def metrics(score):
        r = ranks(dev, score)
        p = rank_thresholds(dev, r)
        return {"rule": p, "data": measure(dev, score, p)}

    x = dev["features"]
    z = infer(w, dev)
    report = {
        "train_frames": len(train["status"]),
        "train_rows": len(train["ix"]),
        "dev_frames": len(dev["status"]),
        "seeds": [72439, 72468],
        "steps": 1050,
        "attempts": [q for q, _ in attempts],
        "best": best,
        "census": metrics(z),
        "correlation": metrics(x[:, 1] - 1.0),
        "manual": metrics(infer(prior, dev)),
    }
    thresholds = np.array(
        [best["rule"][k] for k in ("direct", "floor", "gap", "suggest", "slide")],
        dtype="<f",
    )
    raw = np.r_[w, thresholds].astype("<f").tobytes()
    (OUT / "metric.bin").write_bytes(raw)
    report["sha256"] = sha256(raw).hexdigest()
    (OUT / "metric.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    for k in ("census", "correlation", "manual"):
        print(k, report[k]["data"]["all"], flush=True)


if __name__ == "__main__":
    run()
