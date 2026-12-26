"""Fit a compact OCR-line reranker. Only development chooses step and threshold."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shira.optim import optimizer
from shira.read_target import forward


def summary(result, copies):
    actual = copies > 0
    overall = int(actual.sum())
    hits = int((actual & (result == 1)).sum())
    wrong = int((actual & (result == 0)).sum())
    return {
        "n": overall,
        "hit": hits,
        "wrong": wrong,
        "abstain": overall - hits - wrong,
        "precision": round(hits / max(1, hits + wrong), 5),
        "hit_rate": round(hits / max(1, overall), 5),
        "absent_hard_n": int((copies == -2).sum()),
        "absent_hard_selected": int(((copies == -2) & (result >= 0)).sum()),
        "absent_n": int((copies == -1).sum()),
        "absent_selected": int(((copies == -1) & (result >= 0)).sum()),
    }


def score(y, g, scores):
    # Map back from pairs to requests, including empty screens.
    index = np.arange(len(scores))
    owners = np.repeat(np.arange(len(g)), g[:, 1] - g[:, 0])
    mx = np.full(len(g), -np.inf)
    np.maximum.at(mx, owners, scores)
    chosen = np.full(len(g), len(scores), np.int64)
    np.minimum.at(chosen, owners, np.where(scores == mx[owners], index, len(scores)))
    correct = np.r_[y, 0].astype(np.int32)[chosen]
    return mx, correct


def metrics(x, y, g, weights, t):
    conf, correct = score(y, g, forward(x, weights))
    output = np.where(conf >= t, correct, -1)
    present = g[:, 2] > 0
    reachable = np.zeros(len(g), np.int32)
    np.maximum.at(reachable, np.repeat(np.arange(len(g)), g[:, 1] - g[:, 0]), y)
    return {
        "pairs": len(x),
        "ocr_ceiling": int(g[present, 5].sum()),
        "retrieval_ceiling": int(reachable[present].sum()),
        "literal": summary(g[:, 3], g[:, 2]),
        "previous": summary(g[:, 4], g[:, 2]),
        "ranked": summary(np.where(conf > -np.inf, correct, -1), g[:, 2]),
        "selected": summary(output, g[:, 2]),
        "unique_selected": summary(output[g[:, 2] == 1], g[g[:, 2] == 1, 2]),
    }


def arrays(root, split):
    with np.load(root / (split + ".npz"), allow_pickle=False) as data:
        return tuple(data[k] for k in ["x", "y", "groups"])


def serialize(model):
    d = {}
    for i, layer in enumerate(model[::2]):
        d[f"w{i}"] = layer.weight.detach().numpy().T.copy()
        d[f"b{i}"] = layer.bias.detach().numpy().copy()
    return d


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    start = time.perf_counter()
    devs = [arrays(src, "dev") for src in a.root]
    x, y = (
        torch.from_numpy(np.concatenate(v)).float()
        for v in zip(*(arrays(s, "train")[:2] for s in a.root))
    )
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 32),
        nn.ReLU(),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    )
    opt = optimizer(a.optimizer, net.parameters(), a.lr)
    pos = torch.tensor(2.0)
    best = -float("inf")
    report = {
        "optimizer": a.optimizer,
        "seed": a.seed,
        "lr": a.lr,
        "training_pairs": len(x),
        "positive_pairs": int(y.sum()),
        "parameters": sum(p.numel() for p in net.parameters()),
        "curves": [],
    }
    for epoch in range(1, a.epochs + 1):
        net.train()
        for idx in torch.randperm(len(x)).split(768):
            opt.zero_grad(set_to_none=True)
            out = net(x[idx])[:, 0]
            loss = F.binary_cross_entropy_with_logits(out, y[idx], pos_weight=pos)
            loss.backward()
            opt.step()
        net.eval()
        weights = serialize(net)
        with torch.no_grad():
            ref = net(torch.from_numpy(devs[0][0]))[:, 0].numpy()
        assert np.allclose(forward(devs[0][0], weights), ref, atol=1e-5)
        vals = []
        labels = []
        totals = []
        for vx, vy, vg in devs:
            mx, ok = score(vy, vg, forward(vx, weights))
            vals.append(mx)
            labels.append(ok)
            totals.append(len(mx))
        # Equal weight per dataset, even if synthetic scenes have many buttons.
        order = np.argsort(-np.concatenate(vals))
        probs = np.concatenate(vals)[order]
        point = np.where(np.concatenate(labels)[order], 1.0, -1.5)
        gain = (point * np.repeat(1000.0 / np.array(totals), totals)[order]).cumsum()
        gain[np.r_[probs[1:] == probs[:-1], False] | ~np.isfinite(probs)] = -np.inf
        ix = int(gain.argmax())
        value = float(gain[ix])
        thresh = float(probs[ix])
        report["curves"].append([epoch, round(value, 5), round(thresh, 6)])
        if value > best:
            best = value
            selected = weights
            threshold = thresh
            report.update(best_epoch=epoch, threshold=threshold)
    a.out.mkdir(exist_ok=True, parents=True)
    np.savez(a.out / "read_target.npz", **selected, threshold=np.float32(threshold))
    report.update(seconds=round(time.perf_counter() - start, 3))
    for src, dev in zip(a.root, devs):
        report[src.name] = {"dev": metrics(*dev, selected, threshold)}
        if a.test:
            report[src.name]["test"] = metrics(
                *arrays(src, "test"), selected, threshold
            )
        print(src.name, report[src.name]["dev"]["selected"])
    print("best", best, report["best_epoch"], threshold)
    (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, nargs="+", default=[Path("runs/read-target")])
    p.add_argument("--out", type=Path, default=Path("runs/read-a"))
    p.add_argument("--optimizer", choices=["adamw", "shira"], default="shira")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--seed", type=int, default=9701)
    p.add_argument("--test", action="store_true")
    run(p.parse_args())
