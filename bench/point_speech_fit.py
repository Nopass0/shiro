"""Train a small setwise reject-or-point scorer for a spoken window hint."""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import operator
import time
from pathlib import Path

import numpy as np

from bench.one_rank import GRAPH
from bench.point_speech_data import HOME, captions, items
from shira.one_value import edits
from shira.point_speech import choose, request, shortlist

SPLITS = {
    "train": "2642e3c3073341333f8ec37c9719907818ee6016353945f7ceee916e958e690b",
    "dev": "61f419ed08f182a9ff0668d21883ed1c9e7b61098379f8930bd0ebcf6d897ac4",
    "test": "258f9473e68d897093ae3fdd235f6b52f59e01bb1ec43ff8d3b7262461bdb066",
    "new": "a446ed5deda84b89a40cc25474a6749899e22e670d74ad63abfe90ff1bfdc6e5",
}


def displays(part, *, paired=False):
    groups = captions(part)
    all_words = functools.reduce(operator.iadd, groups, [])
    if paired:
        yield from twins(part, all_words, groups)
        return
    for i, spec in enumerate(items(part)):
        _, block, pos, mode, _, caption, _ = spec
        base = groups[block].copy()
        if not caption:
            yield i, spec, mode, base, -1
            continue
        assert caption == base[pos]
        # Independent display layouts. All candidates occupy identical font areas.
        rest = [s for s in all_words if s not in base]
        near = sorted(rest, key=lambda w: (edits(w, caption), w))[:4]
        rng = np.random.default_rng(i + 924)
        screen = base + near
        rng.shuffle(screen)
        yield i, spec, "present", screen, screen.index(caption)
        absent = screen.copy()
        absent.remove(caption)
        yield i, spec, "absent", absent, -1
        if i % 2 == 0:
            duplicate = screen + [caption]
            yield i, spec, "duplicate", duplicate, -1


def twins(part, all_words, groups):
    # Each utterance has the same number of captions in all conditions.
    # Replace the answer by a decoy instead of removing it. Keep a random
    # number of low-distance competitors, and vary the menu's cardinality.
    for i, spec in enumerate(items(part)):
        _, block, _, mode, _, caption, _ = spec
        rng = np.random.default_rng(i * 11 + 710)
        n = int(rng.choice([3, 5, 7, 9, 10, 11, 14, 15, 16, 18, 20, 23, 26, 31]))
        cue = caption or groups[block][spec[2]]
        pool = sorted(
            (w for w in all_words if w != cue),
            key=lambda w: (edits(w, cue), w),
        )
        m = min(n - 1, int(rng.integers(0, 6)))
        chosen = list(rng.choice(pool[m + 1 :], n - m - 1, replace=False))
        names = [cue, *pool[:m], *(str(w) for w in chosen)]
        rng.shuffle(names)
        if not caption:
            yield i, spec, mode, names, -1
            continue
        target = names.index(cue)
        yield i, spec, "present", names, target
        absent = names.copy()
        absent[target] = pool[m]
        yield i, spec, "absent", absent, -1
        duplicate = names.copy()
        duplicate[(target + int(rng.integers(1, n))) % n] = cue
        yield i, spec, "duplicate", duplicate, -1


def get(root, part, *, partial=False, paired=False):
    specs = items(part)
    assert hashlib.sha256(repr(specs).encode()).hexdigest() == SPLITS[part]
    old = None
    rows = []
    digest = hashlib.sha256()
    times = []
    sizes = []
    for i, spec, mode, labels, target in displays(part, paired=paired):
        path = root / part / f"{i:05d}.npz"
        if partial and not path.is_file():
            continue
        if old != i:
            with np.load(path, allow_pickle=False) as f:
                assert str(f["graph"]) == GRAPH and str(f["spec"]) == json.dumps(spec)
                raw = str(f["raw"])
                logp = f["scores"].astype("f")
                digest.update(raw.encode())
                digest.update(logp.tobytes())
            old = i
        t = time.thread_time_ns()
        a = shortlist(raw, logp, labels)
        times.append((time.thread_time_ns() - t) / 1e6)
        parsed = request(raw)
        direct = (
            labels.index(parsed[1]) if parsed and labels.count(parsed[1]) == 1 else -1
        )
        oracle = bool(target >= 0 and a and target in a.ranks)
        ctc = -1
        if a:
            sizes.append(len(a.names))
            pos = int(a.features[:, 0].argmax())
            if a.names.count(a.names[pos]) == 1:
                ctc = int(a.ranks[pos])
        rows.append(
            {
                "id": i,
                "group": mode,
                "cue": spec[3],
                "target": target,
                "a": a,
                "direct": direct,
                "ctc": ctc,
                "available": oracle,
            }
        )
    meta = {
        "sha": digest.hexdigest(),
        "observations": len({r["id"] for r in rows}),
        "queries": len(rows),
        "evidence": len(sizes),
        "max_rank": max(sizes, default=0),
        "available": sum(r["available"] for r in rows),
        "thread_ms": np.percentile(times, [50, 95, 99, 100]).round(4).tolist(),
    }
    return rows, meta


def metrics(rows, indices, group=None):
    stats = {"positive": 0, "control": 0, "hit": 0, "error": 0, "miss": 0, "false": 0}
    for r, idx in zip(rows, indices, strict=True):
        if group is not None and group not in (r["group"], r["cue"]):
            continue
        if r["target"] < 0:
            stats["control"] += 1
            stats["false"] += int(idx >= 0)
        else:
            stats["positive"] += 1
            key = "hit" if r["target"] == idx else "miss" if idx < 0 else "error"
            stats[key] += 1
    stats["utility"] = int(stats["hit"] - 6 * stats["error"] - 12 * stats["false"])
    return stats


def matrix(rows):
    x = np.zeros((len(rows), 24, 43), "f")
    m = np.zeros((len(rows), 24), bool)
    y = np.full((len(rows),), 24, np.int64)
    for i, r in enumerate(rows):
        a = r["a"]
        if not a:
            continue
        m[i, : len(a.names)] = True
        x[i, : len(a.names), :] = a.features
        if r["available"]:
            y[i] = np.flatnonzero(a.ranks == r["target"])[0]
    return x, m, y


def fit(train, dev, seed, linear, ss, steps):
    import torch
    from torch import nn

    from shira.optim import ShiraStep

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    x, mask, _ = train
    norm = x[mask]
    mean, scale = norm.mean(0), np.maximum(0.1, norm.std(0))

    def tensors(parts):
        f, m, y = parts
        # Padding never contributes logits or losses, even when all candidates miss.
        count = max(1, int(m.sum(1).max()))
        return (
            torch.from_numpy(np.clip((f[:, :count] - mean) / scale, -4, 4)),
            torch.from_numpy(m[:, :count]),
            torch.from_numpy(np.minimum(y, count)),
        )

    tx, tm, ty = tensors(train)
    vx, vm, vy = tensors(dev)
    net = (
        nn.Sequential(nn.Linear(43, 1))
        if linear
        else nn.Sequential(
            nn.Linear(43, 20), nn.SiLU(), nn.Dropout(0.10), nn.Linear(20, 1)
        )
    )
    opt = (
        ShiraStep(net.parameters(), lr=0.004, weight_decay=0.005, cap=0.5)
        if ss
        else torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.005)
    )
    candidates = np.flatnonzero(mask.any(1))
    rnd = np.random.default_rng(seed)

    def task(x, m, y):
        v = net(x).squeeze(-1).masked_fill(~m, -1e4)
        return nn.functional.cross_entropy(nn.functional.pad(v, (0, 1)), y)

    best = float("inf")
    track = []
    for step in range(1, steps + 1):
        net.train()
        picks = rnd.choice(candidates, 64)
        opt.zero_grad(set_to_none=True)
        loss = task(tx[picks], tm[picks], ty[picks])
        loss.backward()
        opt.step()
        if step == 1 or step % 25 == 0:
            net.eval()
            with torch.no_grad():
                val = float(task(vx, vm, vy))
                track.append([step, round(float(loss.detach()), 6), round(val, 6)])
                if val < best:
                    saved = {
                        k: v.detach().numpy().copy()
                        for k, v in net.state_dict().items()
                    }
                    selected = step
                    best = val
    saved.update(mean=mean, scale=scale)
    return saved, {"loss": best, "step": selected, "track": track}


def tune(state, dev):
    estimates = [choose(r["a"], state, 0.50) for r in dev]
    options = []
    for t in range(50, 100):
        cut = float(np.float32(t / 100))
        ix = [v[0] if v and v[1] >= cut else -1 for v in estimates]
        stat = metrics(dev, ix)
        options.append((stat["utility"], -stat["false"], -stat["error"], cut, stat))
    return max(options)[-2:]


def run(a):
    t = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    train, meta = get(a.root, "train", partial=a.partial, paired=True)
    dev, info = get(a.root, "dev", paired=True)
    print(meta, info, flush=True)
    tm, dm = matrix(train), matrix(dev)
    print("direct", metrics(dev, [r["direct"] for r in dev]), flush=True)
    print("ctc", metrics(dev, [r["ctc"] for r in dev]), flush=True)
    fits = {}
    for seed in a.seeds:
        for linear in (True, False):
            for ss in (True, False):
                name = (
                    f"{'linear' if linear else 'hidden'}-{'ss' if ss else 'aw'}-{seed}"
                )
                state, report = fit(tm, dm, seed, linear, ss, a.steps)
                threshold, stats = tune(state, dev)
                state["threshold"] = np.array([threshold], "f")
                fits[name] = {**report, "threshold": threshold, "dev": stats}
                np.savez(a.out / (name + ".npz"), **state)
                print(name, report["step"], round(threshold, 2), stats, flush=True)
    top = max(fits, key=lambda k: (fits[k]["dev"]["utility"], -fits[k]["loss"]))
    log = {
        "train": meta,
        "dev": info,
        "partial": a.partial,
        "chosen": top,
        "fits": fits,
    }
    (a.out / "fit.json").write_text(json.dumps(log, indent=2) + "\n")
    print(top, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HOME)
    p.add_argument("--out", type=Path, default=HOME / "twins")
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--seeds", nargs="+", type=int, default=[197, 617, 947])
    p.add_argument("--partial", action="store_true")
    run(p.parse_args())
