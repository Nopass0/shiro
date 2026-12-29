"""Select a specialist with speaker-held-out validation. No test examples here."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bench.vocal_frames import OTHER, SPEECH, Data, encode, train_set
from shira.optim import optimizer, state_bytes


def make_network(hidden):
    if not hidden:
        return nn.Linear(1545, OTHER + 1)
    return nn.Sequential(
        nn.Linear(1545, hidden), nn.Tanh(), nn.Linear(hidden, OTHER + 1)
    )


def export(net):
    def arrays(layer, name):
        return {
            name + k: getattr(layer, k).detach().cpu().numpy().copy()
            for k in ("weight", "bias")
        }

    if type(net) is nn.Linear:
        return arrays(net, "")
    return dict(**arrays(net[0], "project_"), **arrays(net[-1], ""))


def measurements(p, y, source):
    out = {}
    pred = p.argmax(-1)
    right = pred == y
    confident = (pred < SPEECH) & (p.max(-1) >= 0.65)
    for k, tag in enumerate(("vocal", "esc", "speech", "noise")):
        mask = source == k
        out[tag] = {
            "n": int(mask.sum()),
            "rate": round(float(right[mask].mean()), 6),
            "loss": round(float(-np.log(p[mask, y[mask]].clip(1e-8)).mean()), 6),
            "accepted": int(confident[mask].sum()),
            "accepted_correct": int((confident & right)[mask].sum()),
        }
    return out


def evaluate(model, dev, source, y):
    with torch.inference_mode():
        p = torch.cat([model(z) for z in dev.split(768)]).softmax(-1).numpy()
    return measurements(p, y, source)


def select(whole, views):
    # Task and scene balanced, independent of the size ratio of these datasets.
    accuracy = (
        sum(whole[k]["rate"] + 0.5 * views[k]["rate"] for k in ("esc", "vocal")) / 3
    )
    loss = sum(whole[k]["loss"] + views[k]["loss"] for k in ("esc", "vocal")) / 4
    false = sum(views[k]["accepted"] / views[k]["n"] for k in ("speech", "noise"))
    return round(accuracy - 0.043 * loss - 1.5 * false, 7)


def fit(a, cached, dev, windows, mode, name, hidden, lr):
    key = f"{mode}-{name}-{hidden}-{lr}-{a.seed}"
    root = a.out / key
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    net = make_network(hidden)
    opt = optimizer(name, net.parameters(), lr)
    x, y, weights = cached
    rng = np.random.default_rng(a.seed + 39)
    # Alias-free sampling. The index table is identical for each optimisation
    # algorithm at matched mode and seed, independent of the network shape.
    weight = weights.astype("d")
    sequence = rng.choice(len(x), (a.steps, a.batch), p=weight / weight.sum())
    t0 = time.monotonic()
    best = -100.0
    history = []
    for step, idx in enumerate(sequence, 1):
        net.train()
        z = net(F.dropout(x[idx], p=0.23))
        loss = F.cross_entropy(z, y[idx], label_smoothing=0.018)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % a.every and step != a.steps:
            continue
        net.eval()
        whole = evaluate(net, *dev)
        view = evaluate(net, *windows)
        score = select(whole, view)
        row = {
            "step": step,
            "score": score,
            "time_s": round(time.monotonic() - t0, 2),
            "whole": whole,
            "frames": view,
        }
        history.append(row)
        if score > best:
            best = score
            win = row
            np.savez(root / "head.npz", **export(net))
        print(
            key,
            step,
            score,
            "vocal",
            whole["vocal"]["rate"],
            "esc",
            whole["esc"]["rate"],
            "false",
            view["speech"]["accepted"],
            view["noise"]["accepted"],
            flush=True,
        )
    report = {
        "run": key,
        "hidden": hidden,
        "batch": a.batch,
        "steps": a.steps,
        "lr": lr,
        "seed": a.seed,
        "opt": name,
        "blocks": a.blocks,
        "mode": mode,
        "state_bytes": state_bytes(opt),
        "parameters": sum(p.numel() for p in net.parameters()),
        "selected": win,
        "history": history,
    }
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return {k: v for k, v in report.items() if k != "history"}


def main(a):
    torch.set_num_threads(1)
    data = Data(a.blocks)
    print(
        "counts",
        data.distribution,
        "speakers",
        data.speakers,
        "duplicate",
        data.duplicate,
        "rates",
        data.rates,
        flush=True,
    )
    train = data.view(0)
    valid = data.view(1)
    dev = (torch.from_numpy(encode(valid.mean)), valid.source, valid.labels.astype("l"))
    test_mask = (valid.energy > -1.3) | (np.repeat(valid.source, valid.count) > 0)
    views = (
        torch.from_numpy(encode(valid.samples[test_mask])),
        np.repeat(valid.source, valid.count)[test_mask],
        valid.frames()[test_mask].astype("l"),
    )
    print(
        "train",
        np.bincount(train.source),
        "dev",
        np.bincount(valid.source),
        "windows",
        np.bincount(views[1]),
        flush=True,
    )
    outcomes = []
    a.out.mkdir(parents=True, exist_ok=True)
    for mode in a.modes:
        x, y, weights = train_set(train, mode)
        cached = torch.from_numpy(x), torch.from_numpy(y).long(), weights
        for hidden in a.hidden:
            for name in a.optim:
                entry = fit(
                    a,
                    cached,
                    dev,
                    views,
                    mode,
                    name,
                    hidden,
                    a.lr if hidden else a.linear_lr,
                )
                outcomes.append(entry)
                winner = max(outcomes, key=lambda v: v["selected"]["score"])
                table = {"top": winner["run"], "runs": outcomes}
                (a.out / "summary.json").write_text(json.dumps(table, indent=2) + "\n")
        del x, y, weights, cached
    print("selected", winner["run"], winner["selected"]["score"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=0)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--every", type=int, default=250)
    p.add_argument("--seed", type=int, default=41051)
    p.add_argument("--lr", type=float, default=0.004)
    p.add_argument("--linear-lr", type=float, default=0.021)
    p.add_argument("--hidden", nargs="+", type=int, default=[0, 48])
    p.add_argument(
        "--optim", nargs="+", choices=("adamw", "shira"), default=["adamw", "shira"]
    )
    p.add_argument(
        "--modes", nargs="+", choices=("flat", "energy", "mixed"), default=["mixed"]
    )
    main(p.parse_args())
