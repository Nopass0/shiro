"""Learn a listwise decision over heard words and a single abstention.

The blank logit is zero. Positive rows reward the entire set of valid
alignments for the reference. Rows with no correct candidate teach the
network when to abstain. Training and hyperparameter choice use only
train/dev. Use bench.one_test for withheld words.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench.slot_one import items
from shira.one_value import candidates, fold, read_lexicon, strip

ROOT = Path("runs/relay/one")
DICT = "4689d98c7daf303de3b87c520dead527cc0cb9570278ba53f4a324a52198ecaa"
GRAPH = "b7e843dee0e656374e778171f9eaf0fbf2cc40c3226da45b903f81d5f17d4c59"
PIN = {
    "train": "188705f09d87511f09e1c2b199549b9287400763d1925ddcdaee635a9984c00d",
    "dev": "cf33ca7724f8f134e509859af12dc7daa1275b3260eb65cde9e9d2ef9fc8c20f",
    "test": "a29bf67b16e7d6df972a71b577f783489de27bd922a41fbafcc8c01af493419b",
    "fresh": "67aaf82fbb84060f03b92599aad20bab2099fc33922c258f9aac1debd2f0c9fc",
}


def load(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DICT
    return read_lexicon(path)


def datasets(root, split, book):
    rows = []
    tasks = items(split)
    assert hashlib.sha256(repr(tasks).encode()).hexdigest() == PIN[split]
    elapsed = []
    sha = hashlib.sha256()
    for i, task in enumerate(tasks):
        with np.load(root / split / f"{i:05d}.npz", allow_pickle=False) as f:
            assert str(f["stamp"]) == json.dumps(task) and str(f["graph"]) == GRAPH
            raw = str(f["raw"])
            x = f["scores"]
        sha.update(str(task).encode())
        sha.update(raw.encode())
        sha.update(x.tobytes())
        voice, mode, key, _, y, _ = task
        start = time.perf_counter_ns()
        opt = candidates(raw, key, x.astype("f"), book[key])
        ms = (time.perf_counter_ns() - start) / 1e6
        if opt:
            elapsed.append(ms)
        rows.append(
            {
                "voice": voice,
                "mode": mode,
                "key": key,
                "opt": opt,
                "gold": y,
                "direct": strip(fold(raw), key),
                "seen": y in book[key].original,
                "i": i,
                "hit": bool(y and opt and y in tuple(map(fold, opt.words))),
            }
        )
    return rows, {
        "n": len(rows),
        "input_sha": sha.hexdigest(),
        "features_sha": PIN[split],
        "parsed": len(elapsed),
        "available": sum(r["hit"] for r in rows),
        "lexicon": sum(r["seen"] for r in rows),
        "times_ms": np.percentile(elapsed, [50, 95, 99, 100]).round(3).tolist(),
    }


def matrix(rows):
    n = len(rows)
    x = np.zeros((n, 70, 38), "f")
    mask = np.zeros(x.shape[:2], bool)
    good = np.zeros((n, 71), bool)
    for i, r in enumerate(rows):
        a = r["opt"]
        if a is None:
            good[i, -1] = True
            continue
        m = len(a.words)
        labels = tuple(map(fold, a.words))
        assert m <= 70
        mask[i, :m] = True
        x[i, :m] = a.evidence
        good[i, :m] = [w == r["gold"] for w in labels]
        good[i, -1] = not good[i, :m].any()
    assert np.all(good.any(1))
    return x, mask, good


def evaluate(rows, answers, mode="all"):
    stats = {
        "valid": 0,
        "control": 0,
        "correct": 0,
        "error": 0,
        "miss": 0,
        "false": 0,
        "fixed": 0,
        "spoiled": 0,
    }
    for r, a in zip(rows, answers, strict=True):
        if mode != "all" and mode != r["mode"]:
            continue
        target = r["gold"]
        if target:
            stats["valid"] += 1
            if target == a:
                stats["correct"] += 1
                stats["fixed"] += int(target != r["direct"])
            elif a:
                stats["error"] += 1
                stats["spoiled"] += int(target == r["direct"])
            else:
                stats["miss"] += 1
        else:
            stats["control"] += 1
            stats["false"] += int(bool(a))
    stats["utility"] = stats["correct"] - 3 * stats["error"] - 10 * stats["false"]
    return stats


def refer(rows):
    def winner(a):
        return (
            fold(a.words[np.argmax(a.acoustic + 3 * a.prior)]) if a is not None else ""
        )

    direct = [r["direct"] for r in rows]
    lex = [winner(r["opt"]) for r in rows]
    return {
        k: {
            "direct": evaluate(rows, direct, k),
            "ctc_prior": evaluate(rows, lex, k),
            "available": sum(r["hit"] for r in rows if k in ("all", r["mode"])),
        }
        for k in ("all", "bare", "prefix", "frame")
    }


def fit(train, valid, seed, shira, linear, steps):
    import torch
    from torch import nn

    from shira.optim import ShiraStep

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    x, m, _g = train
    z = x[m]
    mu = z.mean(0)
    sd = np.maximum(z.std(0), 0.1)

    def data(part):
        x, m, g = part
        return (
            torch.from_numpy(np.clip((x - mu) / sd, -4, 4)),
            torch.from_numpy(m),
            torch.from_numpy(g),
        )

    train_x, train_m, train_g = data(train)
    vx, vm, vg = data(valid)
    net = (
        nn.Sequential(nn.Linear(38, 1))
        if linear
        else nn.Sequential(
            nn.Linear(38, 24), nn.SiLU(), nn.Dropout(0.12), nn.Linear(24, 1)
        )
    )
    optim = (
        ShiraStep(net.parameters(), lr=0.004, weight_decay=0.004, cap=0.5)
        if shira
        else torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.004)
    )
    rand = np.random.default_rng(seed)
    picks = np.flatnonzero(m.any(1))
    best = float("inf")
    track = []

    def task(x, mask, g):
        logits = net(x).squeeze(-1).masked_fill(~mask, -1e4)
        all_logits = nn.functional.pad(logits, (0, 1), value=0.0)
        return (
            torch.logsumexp(all_logits, 1)
            - torch.logsumexp(all_logits.masked_fill(~g, -1e4), 1)
        ).mean()

    for step in range(1, steps + 1):
        k = rand.choice(picks, 32)
        net.train()
        optim.zero_grad(set_to_none=True)
        err = task(train_x[k], train_m[k], train_g[k])
        err.backward()
        optim.step()
        if step == 1 or step % 25 == 0:
            net.eval()
            with torch.no_grad():
                val = float(task(vx, vm, vg))
                track.append([step, round(float(err.detach()), 5), round(val, 5)])
                if val < best:
                    saved = {
                        k: v.detach().numpy().copy()
                        for k, v in net.state_dict().items()
                    }
                    chosen = step
                    best = val
    saved.update(mean=mu, sd=sd)
    return saved, {"loss": best, "step": chosen, "track": track}


def choice(rows, params):
    from shira.one_value import rank

    items = [rank(r["opt"], params) if r["opt"] else ("", 0.0) for r in rows]
    table = []
    for t in range(30, 100, 2):
        threshold = float(np.float32(t / 100))
        vals = [fold(w) if p >= threshold else "" for w, p in items]
        stats = evaluate(rows, vals)
        table.append(
            (stats["utility"], -stats["false"], -stats["error"], threshold, stats)
        )
    stat = max(table)
    return stat[-2:]


def run(args):
    root = args.root
    book = load(args.lexicon)
    train, ta = datasets(root, "train", book)
    dev, va = datasets(root, "dev", book)
    print("data", ta, va, flush=True)
    tm, vm = matrix(train), matrix(dev)
    result = {}
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for linear in (True, False):
            for shira in (False, True):
                params, report = fit(tm, vm, seed, shira, linear, args.steps)
                cut, stats = choice(dev, params)
                tag = (
                    f"{'linear' if linear else 'mlp'}-{'ss' if shira else 'aw'}-{seed}"
                )
                params["threshold"] = np.asarray([cut], "f")
                np.savez(out / (tag + ".npz"), **params)
                result[tag] = {**report, "threshold": cut, "dev": stats}
                print(
                    tag,
                    report["step"],
                    round(report["loss"], 3),
                    round(cut, 2),
                    stats,
                    flush=True,
                )
    chosen = max(
        result, key=lambda k: (result[k]["dev"]["utility"], -result[k]["loss"])
    )
    doc = {
        "train": ta,
        "dev": va,
        "compare": refer(dev),
        "fits": result,
        "chosen": chosen,
        "dictionary_sha": DICT,
        "graph": GRAPH,
    }
    (out / "fit.json").write_text(json.dumps(doc, indent=2) + "\n")
    print("dev", chosen, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--lexicon", type=Path, default=ROOT / "table.tsv")
    p.add_argument("--out", type=Path, default=ROOT / "fits")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seeds", type=int, nargs="+", default=[153, 768, 903])
    run(p.parse_args())
