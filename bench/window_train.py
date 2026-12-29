"""Train a listwise CPU click ranker from real screenshots and instructions.

This module intentionally exposes only training and development domains.
The public test is handled separately after a snapshot freeze.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bench.glyph_window import load
from bench.window_set import CACHE, controls, path_for, read
from shira.optim import optimizer, state_bytes
from shira.window_features import Cue, Frame, field_boxes
from shira.window_point import FORMAT, Scorer, evidence


def screenshot(name, data):
    labels = [(*b, k, c) for k, s, role, b, c in data["nodes"] if s == "ocr"]
    glyphs = load(path_for(CACHE, name, "glyph"), visual=False)
    return Frame(data["size"], labels, glyphs, controls(name))


def labels_for(frame, truth):
    l, t, r, b = truth
    x, y = (frame.points / np.asarray([frame.width, frame.height])).T
    valid = (l <= x) & (x <= r) & (t <= y) & (y <= b)
    x0, y0 = (l + r) * 0.5, (t + b) * 0.5
    center = np.minimum(
        1 - 2 * np.abs(x - x0) / (r - l), 1 - 2 * np.abs(y - y0) / (b - t)
    )
    return valid, np.maximum(0, center).astype(np.float32)


@dataclass
class Item:
    frame: int
    domain: str
    roles: tuple
    features: np.ndarray
    y: np.ndarray
    weight: np.ndarray
    points: np.ndarray
    edges: np.ndarray

    @property
    def size(self):
        return len(self.y)


def develop(part):
    if part not in ("train", "dev"):
        raise ValueError("training/development only")
    examples = []
    for i, (name, qs, data) in enumerate(read(part)):
        frame = screenshot(name, data)
        for query, truth in qs:
            cue = Cue.parse(query)
            features = frame.features(cue)
            y, weight = labels_for(frame, truth)
            examples.append(
                Item(
                    i,
                    name.split("/")[0],
                    cue.roles,
                    features,
                    y,
                    weight,
                    frame.points,
                    frame.edges,
                )
            )
    return examples


def augment(count):
    from bench.window_synthetic import render
    from shira.glyph_dense import dense_candidates
    from shira.glyphs import Glyphs
    from shira.quick_ocr import QuickIndex, QuickReader

    index = QuickIndex(
        QuickReader(Path("models/window_read.onnx"), margin=12), limit=350, split=True
    )
    glyphs = Glyphs("models")
    examples = []
    for i in range(count):
        bgr, prompts = render(i, "train")
        index.clear()
        labels = index(bgr)
        frame = Frame(
            bgr.shape[1::-1], labels, dense_candidates(glyphs, bgr), field_boxes(bgr)
        )
        for kind, query, truth in prompts:
            if truth is None:
                continue
            cue = Cue.parse(query)
            y, weight = labels_for(frame, truth)
            examples.append(
                Item(
                    i,
                    "procedural",
                    cue.roles,
                    frame.features(cue),
                    y,
                    weight,
                    frame.points,
                    frame.edges,
                )
            )
    return examples


def compile_data(examples):
    x, y, weights = (
        torch.from_numpy(np.concatenate([getattr(e, key) for e in examples]))
        for key in ("features", "y", "weight")
    )
    starts = np.cumsum([0] + [e.size for e in examples])
    return x, y, weights, starts


def loss(logits, y, weight, groups, n, alpha=0.0):
    # A point in the answer rectangle is acceptable. Assign the total mass
    # to the union, not a single arbitrary positive among overlapping boxes.
    maxima = logits.detach().new_full((n,), -torch.inf)
    maxima.scatter_reduce_(0, groups, logits.detach(), "amax")
    p = (logits - maxima[groups]).exp()
    whole = p.new_zeros(n).index_add_(0, groups, p)
    inside = p.new_zeros(n).index_add_(0, groups, p * y * (1 - alpha + alpha * weight))
    return (whole.log() - inside.clamp(min=1e-25).log()).mean()


def model(dim, hidden):
    return nn.Sequential(
        nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, 1, bias=False)
    )


def weights(net):
    return {
        "weight": net[0].weight.detach().numpy().T.copy(),
        "bias": net[0].bias.detach().numpy().copy(),
        "head": net[2].weight.detach().numpy()[0].copy(),
    }


@torch.no_grad()
def validate(net, assembled):
    x, y, _, starts = assembled
    logits = net(x).ravel().numpy()
    y = y.numpy()
    hits, loss = [], []
    for a, b in pairwise(starts):
        score = logits[a:b]
        ok = y[a:b]
        hits.append(bool(len(ok) and ok[score.argmax()]))
        if ok.any():
            loss.append(np.logaddexp.reduce(score) - np.logaddexp.reduce(score[ok]))
    return np.asarray(hits), float(np.mean(loss))


def fit(
    train,
    dev,
    *,
    method="shira",
    seed=311,
    epochs=22,
    lr=0.004,
    hidden=32,
    batch=32,
    alpha=0.25,
    verbose=False,
    select_last=False,
):
    x, y, w, starts = compile_data(train)
    valid = compile_data(dev)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = model(x.shape[1], hidden)
    opt = optimizer(method, net.parameters(), lr)
    indices = [np.arange(a, b) for a, b in pairwise(starts)]
    pool = np.nonzero([e.y.any() for e in train])[0]
    best, trace = None, []
    tic = time.perf_counter()
    for epoch in range(epochs + 1):
        running = 0.0
        if epoch:
            rng.shuffle(pool)
            for start in range(0, len(pool), batch):
                ids = pool[start : start + batch]
                rows = torch.from_numpy(np.concatenate([indices[i] for i in ids]))
                groups = torch.from_numpy(
                    np.repeat(np.arange(len(ids)), starts[ids + 1] - starts[ids])
                )
                opt.zero_grad(set_to_none=True)
                logits = net(torch.index_select(x, 0, rows)).ravel()
                objective = loss(logits, y[rows], w[rows], groups, len(ids), alpha)
                objective.backward()
                opt.step()
                running += float(objective.detach()) * len(ids)
        hits, dev_loss = validate(net, valid)
        current = {
            "epoch": epoch,
            "train_loss": round(running / len(pool), 5) if epoch else None,
            "dev_hits": int(hits.sum()),
            "dev_loss": round(dev_loss, 5),
        }
        trace.append(current)
        if verbose and (epoch < 5 or epoch % 4 == 0):
            print(method, current, flush=True)
        if best is None or select_last or current["dev_loss"] < best[0]["dev_loss"]:
            best = current, weights(net), hits
    elapsed = time.perf_counter() - tic
    selected, fitted, hits = best
    tags = Counter()
    correct = Counter()
    for item, hit in zip(dev, hits, strict=True):
        for k, yes in zip(
            [
                "check",
                "switch",
                "drop",
                "input",
                "icon",
                "tab",
                "menu",
                "button",
                "link",
                "toolbar",
                "corner",
                "relative",
            ],
            item.roles,
            strict=True,
        ):
            if yes:
                tags[k] += 1
                correct[k] += int(hit)
    summary = {
        "method": method,
        "epochs": epochs,
        "seed": seed,
        "lr": lr,
        "hidden": hidden,
        "alpha": alpha,
        "batch": batch,
        "optimized_queries": len(pool),
        "params": sum(v.numel() for v in net.parameters()),
        "state_bytes": state_bytes(opt),
        "selected": selected,
        "time_sec": round(elapsed, 3),
        "trace": trace,
        "dev_groups": {k: [correct[k], tags[k]] for k in tags},
    }
    return fitted, summary


def logits(fit, x):
    h = x @ fit["weight"] + fit["bias"]
    return (h / (1 + np.exp(-h))) @ fit["head"]


def calibrate(train, method, epochs, seed):
    """Fit a regularized logistic calibrator on domain-held-out predictions.

    All epochs and seeds are fixed before generating cross-fitted predictions.
    No answer, text label or filename is a confidence feature.
    """
    features, truth, groups = [], [], {}
    for domain in sorted({e.domain for e in train} - {"procedural"}):
        pool = [e for e in train if e.domain != domain]
        hold = [e for e in train if e.domain == domain]
        fitted, details = fit(
            pool, hold, seed=seed, method=method, epochs=epochs, select_last=True
        )
        groups[domain] = {"n": len(hold), "hits": details["selected"]["dev_hits"]}
        for e in hold:
            if e.size:
                z = logits(fitted, e.features)
                j = int(z.argmax())
                features.append(evidence(e.features, z, j, e.points, e.edges))
                truth.append(e.y[j])
    # Damped Newton steps on a small set of features. Keep the intercept free.
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    beta = np.zeros(x.shape[1])
    penalty = np.eye(len(beta)) * 0.9
    penalty[0, 0] = 0.0
    for _ in range(12):
        p = 1 / (1 + np.exp(-x @ beta))
        grad = x.T @ (p - y) + penalty @ beta
        info = x.T @ (x * (p * (1 - p))[:, None]) + penalty
        beta -= np.linalg.solve(info, grad)
    return beta.astype(np.float32), groups


def release(train, dev, folder, *, seed=312, epochs=29, method="shira", threshold=0.80):
    arrays, summary = fit(
        train, dev, seed=seed, epochs=epochs, method=method, select_last=True
    )
    calibration, groups = calibrate(train, method, epochs, seed)
    path = folder / "window_point.npz"
    np.savez(
        path, version=FORMAT, threshold=threshold, calibration=calibration, **arrays
    )
    scorer = Scorer(path)
    for e in dev:
        assert np.allclose(
            logits(arrays, e.features), scorer.logits(e.features), atol=1e-6
        )
    print("calibration", calibration.tolist(), groups, flush=True)
    return {
        "training": summary,
        "training_domain_crossfit": groups,
        "threshold": threshold,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=29)
    p.add_argument("--seeds", type=int, nargs="+", default=[312])
    p.add_argument(
        "--methods", nargs="+", choices=["shira", "adamw"], default=["shira", "adamw"]
    )
    p.add_argument("--release", action="store_true")
    p.add_argument("--augment", type=int, default=5)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.folder.mkdir(parents=True, exist_ok=True)
    tic = time.perf_counter()
    train, dev = develop("train"), develop("dev")
    if args.augment:
        train += augment(args.augment)
    print(
        "examples",
        len(train),
        len(dev),
        "points",
        sum(e.size for e in train),
        "seconds",
        round(time.perf_counter() - tic, 2),
        flush=True,
    )
    if args.release:
        result = release(
            train,
            dev,
            args.folder,
            seed=args.seeds[0],
            method=args.methods[0],
            epochs=args.epochs,
        )
        result["examples"] = {
            "train_real": sum(e.domain != "procedural" for e in train),
            "train_procedural": sum(e.domain == "procedural" for e in train),
            "train_points": sum(e.size for e in train),
            "train_no_proposal": sum(not e.y.any() for e in train),
            "dev_real": len(dev),
            "dev_points": sum(e.size for e in dev),
        }
        (args.folder / "release.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        print(result["training"]["selected"])
        return
    for seed in args.seeds:
        for method in args.methods:
            arrays, result = fit(
                train, dev, method=method, epochs=args.epochs, seed=seed, verbose=True
            )
            print({k: v for k, v in result.items() if k != "trace"}, flush=True)
            path = args.folder / f"fit-{method}-{seed}"
            np.savez(path.with_suffix(".npz"), **arrays)
            path.with_suffix(".json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )


if __name__ == "__main__":
    main()
