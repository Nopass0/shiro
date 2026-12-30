"""Learn which visible glyph matches a demonstrated crop. Select on dev only."""

from __future__ import annotations

import copy
import hashlib
import json
import time

import numpy as np
import torch
from torch import nn

from shira.optim import optimizer, state_bytes

from .exemplar_cases import OUT

SOURCES = ("grid", "pair", "desktop")


def join(part):
    batches = []
    offset = 0
    for source in SOURCES:
        v = dict(np.load(OUT / f"{source}-{part}.npz", allow_pickle=False))
        v["ix"] += offset
        offset += len(v["status"])
        batches.append(v)
    return {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}


def same(a, b):
    a = a.astype(np.int64)
    b = b.astype(np.int64)
    overlap = np.maximum(
        np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0
    )
    return 2 * np.prod(overlap, 1) >= np.minimum(
        np.prod(a[:, 2:] - a[:, :2], 1), np.prod(b[:, 2:] - b[:, :2], 1)
    )


def argbest(score, ix, n):
    # Preserve the first candidate on ties, including equal glyphs in different places.
    values = np.full(n, -np.inf, "f")
    np.maximum.at(values, ix, score)
    chosen = np.full(n, len(ix), np.int64)
    passed = (values[ix] == score) & np.isfinite(score)
    np.minimum.at(chosen, ix[passed], np.flatnonzero(passed))
    return chosen, values


def ranks(b, logits):
    ix = b["ix"]
    n = len(b["status"])
    a = b["box"]
    m, top = argbest(logits, ix, n)
    take = m < len(ix)
    good = np.r_[b["goal"], False][m]
    pos = np.vstack([a, np.zeros((1, 4), np.uint32)])[m]
    is_tied = same(pos[ix], a)
    _, rival = argbest(np.where(is_tied, -np.inf, logits), ix, n)
    proof = b["single"]
    direct = (proof[:, 2] < 99999) & (proof[:, 2] > 0)
    different = same(proof[ix], a)
    _, alt = argbest(np.where(different, -np.inf, logits), ix, n)
    top = np.where(take, top, -1e6)
    margin = top - np.maximum(rival, -1e6)
    return {
        "take": take,
        "good": good,
        "pos": pos,
        "top": top,
        "rival": rival,
        "margin": margin,
        "alt": alt,
        "direct": direct,
        "match": take & same(pos, proof),
        "census": (proof[:, 2] < 99999) & (b["status"] >= 0),
    }


def exact(r, cut):
    return r["direct"] & (r["alt"] < cut) & r["census"]


def decide(b, r, rule):
    allow = r["census"] & r["take"]
    confident = (r["top"] >= rule["floor"]) & (r["margin"] >= rule["gap"])
    direct = exact(r, rule["direct"]) & r["match"] & confident
    if "suggest" in rule:
        hint = (
            allow
            & ~r["direct"]
            & (r["top"] >= rule["suggest"])
            & (r["margin"] >= rule["slide"])
        )
    else:
        hint = allow & ~r["direct"] & confident & (r["rival"] < rule["direct"])
    correct = np.where(direct, b["single_ok"], r["good"]) & b["valid"]
    return direct, hint, correct


def policy(b, r):
    best = None
    # Only the development partition is used to set these three scalars.
    lo, hi = np.percentile(r["top"][r["take"]], [10, 99])
    cand = np.unique(np.r_[np.linspace(lo, hi, 19), 0.0])
    cuts = np.unique(np.r_[cand, np.linspace(lo - 3, lo, 6)])
    gaps = np.unique(np.r_[np.linspace(0, max(hi - lo, 2), 16), 0.25, 0.5, 1.0])
    for block in cuts:
        tied = exact(r, block) & r["match"]
        arm = r["take"] & r["census"] & (~r["direct"]) & (r["rival"] < block)
        # Precompute a (case,score,margin) decision cube without gradient tracking.
        live = (r["top"][:, None, None] >= cand[None, :, None]) & (
            r["margin"][:, None, None] >= gaps[None, None, :]
        )
        act = live & tied[:, None, None]
        advice = live & arm[:, None, None]
        a = b["single_ok"] & b["valid"]
        h = r["good"] & b["valid"]
        hit = np.sum(act & a[:, None, None], 0)
        bad = np.sum(act & ~a[:, None, None], 0)
        yes = np.sum(advice & h[:, None, None], 0)
        no = np.sum(advice & ~h[:, None, None], 0)
        false = (bad > 0) | (no > np.floor((yes + no) * 0.02))
        utility = 3 * hit + yes - 7 * no
        idx = np.unravel_index(
            np.argmax(np.where(false, -100000, utility)), utility.shape
        )
        if false[idx]:
            continue
        row = (
            int(utility[idx]),
            int(hit[idx]),
            int(yes[idx]),
            -int(no[idx]),
            float(block),
            float(cand[idx[0]]),
            float(gaps[idx[1]]),
        )
        if best is None or row > best:
            best = row
    if best is None:
        raise ValueError("no viable threshold")
    return {
        "merit": best[0],
        "confirmed": best[1],
        "hints": best[2],
        "wrong_hints": -best[3],
        "direct": float(np.float32(best[4])),
        "floor": float(np.float32(best[5])),
        "gap": float(np.float32(best[6])),
    }


def measure(b, logits, rule):
    r = ranks(b, logits)
    direct, hint, correct = decide(b, r, rule)

    def summary(m):
        n = m & b["valid"]
        top = n & r["take"]
        v = b["cost"][m & (b["status"] >= 0)]
        times = (
            {}
            if len(v) == 0
            else {
                k: np.round(np.percentile(x, [50, 95]), 4).tolist()
                for k, x in [
                    ("pixels", v[:, 0]),
                    ("proposals", v[:, 1]),
                    ("sum", v.sum(1)),
                ]
            }
        )
        return {
            "count": int(m.sum()),
            "targets": int(n.sum()),
            "unusable": int(((b["status"] == -2) & m).sum()),
            "bounded": int(((b["status"] == -3) & m).sum()),
            "first_correct": int((r["good"] & top).sum()),
            "edge_exact": int((r["direct"] & n & b["single_ok"]).sum()),
            "edge_false": int((r["direct"] & m & ~(n & b["single_ok"])).sum()),
            "confirmed": int((direct & m & correct).sum()),
            "wrong": int((direct & m & ~correct).sum()),
            "hints": int((hint & m & correct).sum()),
            "wrong_hints": int((hint & m & ~correct).sum()),
            "withheld": int((m & ~(hint | direct)).sum()),
            "scan_ms": times,
        }

    return {
        tag: summary(m)
        for tag, m in [("all", b["valid"] | True)]
        + [(a, b["mode"] == a) for a in sorted(set(b["mode"]))]
    }


def examples_by_frame(b, score):
    # Retain the 15 most plausible *wrong* locations. Exclude duplicate
    # proposals of the same target. Alternate hard negatives and entire frames.
    i = b["ix"]
    order = np.lexsort((-score, i))
    idx = order[~b["goal"][order]]
    starts = np.flatnonzero(np.r_[True, np.diff(i[idx]) != 0])
    rank = np.arange(len(idx)) - np.repeat(starts, np.diff(np.r_[starts, len(idx)]))
    keep = rank < 15
    n = len(b["status"])
    rows = np.full((n, 15), len(i), np.int64)
    rows[i[idx[keep]], rank[keep]] = idx[keep]
    best, _ = argbest(np.where(b["goal"], score, -np.inf), i, n)
    chosen = b["valid"] & (best < len(i)) & (rows[:, 0] != len(i))
    return np.column_stack([best[chosen], rows[chosen]])


def fit(train, dev, method, width, steps, lr, seed, paired):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    ix = train["ix"]
    feat = train["features"]
    mask = ~train["ambiguous"][ix]
    y = train["goal"]
    positive = np.flatnonzero(mask & y)
    neg = np.flatnonzero(mask & ~y)
    hard = neg[feat[neg, 1] > 0.46]
    groups = examples_by_frame(train, (feat[:, 1] + feat[:, 22] + feat[:, 25]) * 0.333)
    mean = feat[mask].mean(0, dtype=np.float64).astype("f")
    scale = 1 / np.maximum(feat[mask].std(0, dtype=np.float64).astype("f"), 0.05)
    x = torch.from_numpy((feat - mean) * scale)
    target = torch.from_numpy(y.astype("f"))
    pad = torch.cat([x, torch.zeros_like(x[:1])], 0)
    val = torch.from_numpy((dev["features"] - mean) * scale)
    net = nn.Sequential(nn.Linear(x.size(1), width), nn.Tanh(), nn.Linear(width, 1))
    opt = optimizer(method, net.parameters(), lr)
    fn = nn.BCEWithLogitsLoss()
    start = time.perf_counter()
    history = []
    best = None
    for step in range(steps):
        batch = np.r_[
            rng.choice(positive, 180), rng.choice(neg, 130), rng.choice(hard, 328)
        ]
        opt.zero_grad()
        loss = fn(net(x[batch]).flatten(), target[batch])
        if paired:
            g = groups[rng.integers(len(groups), size=64)]
            logit = net(pad[g]).squeeze(-1)
            valid = torch.from_numpy(g != len(ix))
            logit = logit.masked_fill(~valid, -1e5)
            rank = torch.logsumexp(logit - logit[:, :1], dim=1).mean()
            loss = loss + 0.44 * rank
        loss.backward()
        opt.step()
        if (step + 1) % 350 == 0:
            with torch.no_grad():
                scores = net(val).flatten().numpy()
            r = ranks(dev, scores)
            candidate = policy(dev, r)
            history.append([step + 1, candidate["merit"]])
            if best is None or best["rule"]["merit"] < candidate["merit"]:
                best = {
                    "model": copy.deepcopy(net),
                    "rule": candidate,
                    "step": step + 1,
                }
    network = best.pop("model")
    best.update(
        method=method,
        width=width,
        paired=paired,
        seed=seed,
        lr=lr,
        steps=steps,
        parameters=sum(p.numel() for p in net.parameters()),
        memory=state_bytes(opt),
        history=history,
        seconds=round(time.perf_counter() - start, 4),
    )
    with torch.no_grad():
        w, b, c, d = (p.numpy() for p in network.parameters())
        # Fold the training normalization into the projection.
        w = w * scale[None]
        b = b - w @ mean
        state = np.concatenate([w.ravel(), b, c.ravel(), d]).astype("<f")
    print(method, width, best["history"], best["rule"], flush=True)
    return best, state


def infer(state, x):
    z = state
    width = (len(z) - 1) // 38
    assert len(z) == 38 * width + 1
    w = z[: 36 * width].reshape(width, 36)
    return np.tanh(x @ w.T + z[36 * width : 37 * width]) @ z[37 * width : -1] + z[-1]


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def train_run():
    train, dev = join("train"), join("dev")
    print(
        "train",
        len(train["status"]),
        len(train["ix"]),
        "dev",
        len(dev["status"]),
        flush=True,
    )
    torch.set_num_threads(1)
    attempts = []
    for method, width, lr, paired in [
        ("shira", 24, 0.0023, True),
        ("adamw", 24, 0.0048, True),
        ("shira", 8, 0.003, True),
        ("adamw", 8, 0.007, True),
        ("shira", 48, 0.002, True),
        ("adamw", 48, 0.003, True),
        ("shira", 24, 0.0023, False),
        ("adamw", 24, 0.0048, False),
    ]:
        attempts.append(fit(train, dev, method, width, 1400, lr, 13004 + width, paired))
    best, state = max(attempts, key=lambda v: v[0]["rule"]["merit"])
    logits = infer(state, dev["features"])
    rule = best["rule"]
    data = np.r_[state, [rule["direct"], rule["floor"], rule["gap"]]].astype("<f")
    path = OUT / "selected.bin"
    path.write_bytes(data.tobytes())
    stats = {
        "sha256": digest(path),
        "train_frames": len(train["status"]),
        "train_rows": len(train["ix"]),
        "calibration_frames": len(dev["status"]),
        "winner": best,
        "attempts": [a for a, _ in attempts],
        "census": measure(dev, logits, rule),
        "correlation": measure(
            dev, dev["features"][:, 1], policy(dev, ranks(dev, dev["features"][:, 1]))
        ),
    }
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2) + "\n", "utf8")
    print(
        "best",
        best["method"],
        best["width"],
        best["step"],
        stats["census"]["all"],
        flush=True,
    )


if __name__ == "__main__":
    train_run()
