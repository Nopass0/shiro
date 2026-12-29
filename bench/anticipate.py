"""Paired playback simulations. Choose a first-dip threshold on dev only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bench.turns import CACHE
from shira.anticipate import SIZE, WIDTH
from shira.optim import optimizer, state_bytes


def batch(z, part):
    keep = z["split"] == part
    group, kind, env, start, first, offset, size = (
        z[k][keep]
        for k in ("group", "kind", "env", "start", "first", "offset", "length")
    )
    n = len(size)
    ix = np.repeat(np.arange(n), size)
    tick = np.arange(len(ix)) - np.repeat(np.cumsum(size) - size, size)
    pos = start >= 0
    label = pos & (first >= 0) & ((first + 1) * 512 >= start)
    distance = first[ix] - tick
    valid = (start[ix] <= (tick + 1) * 512) & label[ix]
    target = valid & (distance >= 1) & (distance <= 3)
    x = z["x"][offset[ix] + tick]
    # Do not train a negative on a real word that the existing VAD missed
    # or on the confirmation block (no decision is made on that block).
    learn = ((tick != first[ix]) & (label[ix] | ~pos[ix])) | (
        pos[ix] & (start[ix] > (tick + 1) * 512)
    )
    if len(set(group).intersection(z["group"][~keep])):
        raise ValueError("overlapping sources")
    return {
        "group": group,
        "kind": kind,
        "env": env,
        "start": start,
        "first": first,
        "size": size,
        "tick": tick,
        "ix": ix,
        "x": x,
        "learn": learn,
        "pos": pos,
        "target": target,
        "confirmed": label,
    }


def valid(scores, batch):
    x = batch["x"]
    # Only a block before the first regular onset, with no matched echo.
    mask = (x[:, -WIDTH + 3] == 0) & (batch["tick"] != batch["first"][batch["ix"]])
    return np.where(mask, scores, -np.inf)


def evaluate(scores, b, threshold, details=False):
    starts = np.r_[0, np.cumsum(b["size"])[:-1]]
    first = np.minimum.reduceat(
        np.where(scores >= threshold, b["tick"], 100000), starts
    )
    fired = first < 100000
    real = b["pos"]
    event = b["confirmed"]
    base = b["first"]
    dist = base - first
    premature = fired & real & (first * 512 + 512 < b["start"])
    # A gain dip lasts 128 ms. Credit is deliberately capped at three frames.
    hit = event & ~premature & fired & (dist >= 1) & (dist <= 3)
    save = np.where(hit, dist * 32, 0)
    spurious = fired & ~hit
    dry = b["env"] == "dry"
    other = b["kind"] == "ambient"
    far = b["kind"] == "far"
    delays = (base + 1) * 32.0 - b["start"] / 16.0
    score = (save.sum() - 160 * spurious.sum()) / max(1, event.sum())
    row = {
        "cut": float(threshold),
        "merit": round(float(score), 5),
        "advanced": int(hit.sum()),
        "saved_ms": round(float(save.sum() / max(1, event.sum())), 3),
        "early": int(premature.sum()),
        "nuisance": int((fired & ~real).sum()),
        "wasted": int(spurious.sum()),
    }
    if details:
        row.update(
            user=int(real.sum()),
            base=int(event.sum()),
            misses=int((real & (base < 0)).sum()),
            early_base=int((real & (base >= 0) & ~event).sum()),
            noise=int((~real).sum()),
            saves=[int((save == d).sum()) for d in (0, 32, 64, 96)],
            native_onset_ms=np.percentile(delays[event], [25, 50, 95])
            .round(3)
            .tolist(),
            lead_onset_ms=np.percentile((delays - save)[event], [25, 50, 95])
            .round(3)
            .tolist(),
            spoken={},
            noise_counts={},
        )
        row["saves"][0] -= int((~event).sum())
        for name, mask in (
            ("dry", dry),
            ("echo", ~dry),
            ("short", b["kind"] == "command"),
            ("sentences", b["kind"] == "sentence"),
            ("other", b["kind"] == "word"),
        ):
            row["spoken"][name] = [int((hit & mask).sum()), int((event & mask).sum())]
        for name, mask in (("far", far), ("ambient", other)):
            row["noise_counts"][name] = [
                int((fired & mask).sum()),
                int(((base >= 0) & mask).sum()),
                int(mask.sum()),
            ]
    return row


def tune(scores, b):
    # Search quantiles at the *whole non-speech trial* level to avoid
    # dilution by silence. One false on 250 negative clips costs 0.4%.
    idx = np.r_[0, np.cumsum(b["size"])[:-1]]
    peaks = np.maximum.reduceat(scores, idx)
    max_false = int(0.012 * (~b["pos"]).sum())
    negative = np.sort(peaks[~b["pos"]])[::-1]
    bound = float(np.nextafter(negative[max_false], np.float32(np.inf)))
    cuts = np.unique(
        np.r_[
            np.linspace(bound, max(bound, float(peaks.max())), 130),
            bound,
            peaks.max() + 1.0,
        ]
    )
    rows = (evaluate(scores, b, t) for t in cuts)
    best = max(
        (r for r in rows if r["nuisance"] <= max_false),
        key=lambda r: (r["merit"], -r["wasted"], r["cut"]),
    )
    return evaluate(scores, b, best["cut"], True)


def infer(params, x):
    h = np.tanh((x @ params["a"]) + params["b"])
    return np.asarray(h @ params["c"] + params["d"], "f")


def fit(b, dev, n, seed, name, lr, steps, ratio):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    split = b["target"]
    pos = np.flatnonzero(b["learn"] & split)
    neg = np.flatnonzero(b["learn"] & ~split)
    high = neg[b["x"][neg, -WIDTH] > 0.08]
    x = b["x"]
    shift = x[b["learn"]].mean(0)
    scale = 1 / np.maximum(x[b["learn"]].std(0), 0.1)
    x = torch.from_numpy((x - shift) * scale)
    model = nn.Sequential(nn.Linear(SIZE, n), nn.Tanh(), nn.Linear(n, 1))
    opt = optimizer(name, model.parameters(), lr)
    y = torch.from_numpy(split.astype("f"))
    best = None
    for step in range(1, steps + 1):
        indices = np.r_[
            rng.choice(pos, 96), rng.choice(neg, 384 - ratio), rng.choice(high, ratio)
        ]
        score = model(x[indices]).flatten()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(score, y[indices])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 250:
            continue
        w, bias, c, d = [v.detach().numpy().copy() for v in model.parameters()]
        a = (w * scale).T.copy()
        param = {"a": a, "b": bias - shift @ a, "c": c.flatten(), "d": d[0]}
        dev_scores = valid(infer(param, dev["x"]), dev)
        row = tune(dev_scores, dev)
        if best is None or row["merit"] > best[0]["merit"]:
            row.update(
                width=n,
                seed=seed,
                optimizer=name,
                lr=lr,
                step=step,
                ratio=ratio,
                state_bytes=state_bytes(opt),
                params=sum(v.numel() for v in model.parameters()),
            )
            best = (row, param)
    return best


def simple(b):
    x = b["x"]
    prob = x[:, -WIDTH]
    return {"p": valid(prob, b), "pair": valid(np.minimum(prob, x[:, -2 * WIDTH]), b)}


def run(cache, out, check):
    torch.set_num_threads(1)
    with np.load(cache, allow_pickle=False) as saved:
        if check:
            test = batch(saved, 2)
        else:
            train, dev = (batch(saved, i) for i in (0, 1))
    path = out / "anticipate.npz"
    report = out / "fit.json"
    if check:
        data = json.loads(report.read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != data["weights"]:
            raise ValueError("unfrozen deployment")
        with np.load(path, allow_pickle=False) as f:
            preds = valid(infer(f, test["x"]), test)
        results = {
            k: evaluate(v, test, data[k]["cut"], True) for k, v in simple(test).items()
        }
        results["learned"] = evaluate(preds, test, data["selected"]["cut"], True)
        (out / "check.json").write_text(json.dumps(results, indent=2) + "\n")
        print(results["learned"])
        return
    out.mkdir(parents=True, exist_ok=True)
    plan = [
        (seed, n, ratio, name, lr)
        for seed in (12488, 10578)
        for n, ratio in ((8, 48), (24, 48), (24, 144))
        for name, lr in (("shira", 0.006), ("adamw", 0.006))
    ]
    baseline = {k: tune(v, dev) for k, v in simple(dev).items()}
    print(
        "limits",
        [(k, v["merit"], v["advanced"], v["nuisance"]) for k, v in baseline.items()],
    )
    best = None
    trials = []
    for seed, n, ratio, name, lr in plan:
        row, param = fit(train, dev, n, seed, name, lr, 1500, ratio)
        print(
            name,
            seed,
            n,
            ratio,
            row["merit"],
            row["advanced"],
            row["nuisance"],
            row["wasted"],
            flush=True,
        )
        trials.append(row)
        if not best or row["merit"] > best[0]["merit"]:
            best = row, param
    row, param = best
    np.savez(path, **param, cut=np.float32(row["cut"]))
    selected = dict(**row)
    selected["cut"] = float(np.float32(row["cut"]))
    data = dict(
        train=len(train["group"]),
        dev=len(dev["group"]),
        steps=1500,
        selected=selected,
        trials=trials,
        **baseline,
        weights=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    report.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
