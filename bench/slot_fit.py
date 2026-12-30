"""Train on unseen values. The scorer may veto an editable suggestion, never write."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench.slot_examples import clean, rows
from shira.slot_ear import evidence, exact


def examples(root, part, *, limit=0):
    items = rows(part)
    cache = root / part
    data = []
    checksum = hashlib.sha256()
    graph = None
    for i, line in enumerate(items):
        path = cache / f"{i:04d}.npz"
        if limit and i >= limit:
            break
        with np.load(path, allow_pickle=False) as f:
            expected = json.dumps(line, sort_keys=True)
            assert str(f["spec"]) == expected
            one_graph = str(f["graph"])
            assert graph is None or graph == one_graph
            graph = one_graph
            x = f["matrix"]
            raw = str(f["raw"])
            n = int(f["bursts"])
            duration = int(f["duration"])
        checksum.update(expected.encode())
        checksum.update(raw.encode())
        checksum.update(x.tobytes())
        keys = line["keys"]
        target = tuple(clean(t) for t in line["values"])
        b = exact(raw, keys)
        start = time.perf_counter_ns()
        ev = evidence(raw, keys, x)
        cost = (time.perf_counter_ns() - start) / 1000
        data.append(
            {
                "id": i,
                "target": target,
                "voice": line["voice"],
                "new": line["new_fields"],
                "valid": bool(target),
                "reference": clean(line["text"][:-1]),
                "burst": n,
                "duration": duration,
                "keys": keys,
                "raw": raw,
                "ms": cost / 1000,
                "kind": line["type"],
                "ev": ev,
                "base": b,
                "correct": bool(ev and tuple(map(clean, ev.values)) == target),
            }
        )
    return data, checksum.hexdigest(), graph


def matrix(data):
    return np.stack([row["ev"].features for row in data if row["ev"]]), np.asarray(
        [float(row["correct"]) for row in data if row["ev"]], np.float32
    )


def compare(rows, mode="base", scores=None, threshold=None, subset=lambda d: True):
    correct = wrong = abstain = action = out = 0
    valid = other = changed = fixes = 0
    accepted = []
    for i, d in enumerate(rows):
        if not subset(d):
            continue
        if d["valid"]:
            valid += 1
        else:
            other += 1
        if mode == "base":
            result = d["base"]
        elif d["ev"] and (scores is None or scores[i] >= threshold):
            result = d["ev"].values
        else:
            result = None
        if result:
            accepted.append(i)
            hit = tuple(map(clean, result)) == d["target"]
            correct += int(hit)
            wrong += int(d["valid"] and not hit)
            action += int(not d["valid"])
            if d["base"] != result:
                changed += 1
                fixes += int(hit)
        elif d["valid"]:
            abstain += 1
        else:
            out += 1
    assert valid + other == correct + wrong + action + abstain + out
    utility = int(correct - 3 * wrong - 10 * action)
    return {
        "positive": valid,
        "control": other,
        "correct": correct,
        "error": wrong,
        "miss": abstain,
        "false": action,
        "blocked": out,
        "added": changed,
        "rescued": fixes,
        "utility": utility,
        "accuracy_within": round(correct / max(1, len(accepted)), 4),
    }


def vector(rows, pred):
    scores = np.full(len(rows), -1.0, np.float32)
    scores[[i for i, d in enumerate(rows) if d["ev"]]] = pred
    return scores


def train(a):
    import torch
    from torch import nn

    from shira.optim import ShiraStep

    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rows, sha, graph = examples(a.input, "train", limit=a.limit)
    dev, dev_sha, dev_graph = examples(a.input, "dev")
    assert graph == dev_graph
    x, y = matrix(rows)
    valid, targets = matrix(dev)
    mean, sd = x.mean(0), np.maximum(x.std(0), 0.1)
    xf = torch.from_numpy(np.clip((x - mean) / sd, -4.0, 4.0))
    xv = torch.from_numpy(np.clip((valid - mean) / sd, -4.0, 4.0))
    yf = torch.from_numpy(y)
    yv = torch.from_numpy(targets)
    print("train", x.shape, y.sum(), "dev", valid.shape, targets.sum())
    net = nn.Sequential(
        nn.Linear(63, 16), nn.SiLU(), nn.Dropout(0.14), nn.Linear(16, 1)
    )
    if a.linear:
        net = nn.Sequential(nn.Linear(63, 1))
    opt = (
        ShiraStep(net.parameters(), lr=0.004, weight_decay=0.005, cap=0.5)
        if not a.adam
        else torch.optim.AdamW(net.parameters(), lr=0.004)
    )
    rand = np.random.default_rng(a.seed)
    best = float("inf")
    loss = nn.BCEWithLogitsLoss()
    track = []
    for step in range(1, a.steps + 1):
        subset = rand.integers(0, len(x), 64)
        net.train()
        opt.zero_grad(set_to_none=True)
        z = net(xf[subset])[:, 0]
        err = loss(z, yf[subset])
        err.backward()
        opt.step()
        if step == 1 or step % 15 == 0:
            with torch.no_grad():
                net.eval()
                out = net(xv)[:, 0]
                val = float(loss(out, yv))
                track.append([step, round(float(err.detach()), 5), round(val, 5)])
                if val < best:
                    best = val
                    saved = {
                        k: t.detach().numpy().copy()
                        for k, t in net.state_dict().items()
                    }
                    saved.update({"mean": mean, "sd": sd})
                    selected = step
                    preds = out.sigmoid().numpy()
    scores = vector(dev, preds)
    options = []
    for thr in np.arange(0.30, 0.991, 0.01):
        cnt = compare(dev, "gated", scores, float(thr))
        options.append(
            (cnt["utility"], -cnt["false"], cnt["correct"], round(float(thr), 3))
        )
    stat = max(options)
    threshold = stat[-1]
    saved["threshold"] = np.array([threshold], np.float32)
    base = a.out / a.tag
    base.mkdir(parents=True, exist_ok=True)
    np.savez(base / "slot_ear.npz", **saved)
    info = {
        "params": sum(k.numel() for k in net.parameters()),
        "train": len(rows),
        "count": len(x),
        "sha": sha,
        "dev_sha": dev_sha,
        "graph": graph,
        "seed": a.seed,
        "optimizer": "AdamW" if a.adam else "ShiraStep",
        "step": selected,
        "loss": best,
        "threshold": threshold,
        "asr": compare(dev),
        "open": compare(dev, "open"),
        "gated": compare(dev, "gated", scores, threshold),
        "track": track,
    }
    (base / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(a.tag, selected, round(best, 4), threshold, info["gated"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--input", type=Path, default=Path("runs/relay/dictation"))
    p.add_argument("--out", type=Path, default=Path("runs/relay/slots"))
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--seed", type=int, default=250)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--linear", action="store_true")
    p.add_argument("--adam", action="store_true")
    train(p.parse_args())
