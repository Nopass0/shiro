"""Fit two compact visual scorers on self-rendered train dialogs only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from bench.window_dialog import (
    MODELS,
    compile_fixture,
    missing,
    pages,
    run,
)
from shira.optim import optimizer
from shira.window_control import (
    DIRECTIONS,
    FORMAT,
    SIDE,
    WIDTH,
    field_features,
    symbols,
)
from shira.window_point import WindowPoint
from shira.window_text import Cue


def examples(folder):
    engine = WindowPoint(MODELS)
    x_arrow, y_arrow = [], []
    fields = []
    missed = 0
    arrows = 0
    for frame, tasks in pages(folder):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        indexed = engine._frame(frame, Cue.parse("input field"), lambda: False)
        centers = indexed.points[indexed.end :]
        boxes, x = symbols(frame)
        y = np.full(len(x), len(DIRECTIONS), np.int64)
        present = set()
        for task in tasks:
            if task.kind == "arrow":
                arrows += 1
                for j, (l, t, r, b) in enumerate(boxes):
                    if task.contains(((l + r) // 2, (t + b) // 2)):
                        y[j] = DIRECTIONS.index(task.label.lower())
                        present.add(task.index)
            if task.entry:
                gt = [j for j, p in enumerate(centers) if task.contains(p)]
                if not gt:
                    missed += 1
                    continue
                cue = Cue.parse(task.instruction())
                fields.append((field_features(indexed, gray, cue), gt[0]))
        x_arrow.append(x)
        y_arrow.append(y)
        missed += 3 - len(present)
        ru = any("А" <= c <= "я" for c in tasks[-1].label)
        for name in missing(ru, "train"):
            fields.append((field_features(indexed, gray, Cue.parse(name)), -1))
    return fields, np.concatenate(x_arrow), np.concatenate(y_arrow), missed, arrows


def fit(folder, output, seed=147, epochs=120):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    samples, arrows, arrow_y, missed, narr = examples(folder)
    span = max(len(x) for x, _ in samples) + 1
    ft = torch.zeros((len(samples), span, WIDTH))
    mask = torch.zeros((len(samples), span), dtype=torch.bool)
    goal = torch.empty(len(samples), dtype=torch.long)
    for i, (x, j) in enumerate(samples):
        ft[i, : len(x)] = torch.from_numpy(x)
        goal[i] = j if j >= 0 else span - 1
        mask[i, : len(x)] = True
    net = nn.Sequential(nn.Linear(WIDTH, 20), nn.SiLU(), nn.Linear(20, 1, bias=False))
    opt = optimizer("shira", net.parameters(), 0.023)
    loss = nn.CrossEntropyLoss()
    curve = []
    for epoch in range(epochs):
        for ids in np.array_split(rng.permutation(len(ft)), 8):
            out = net(ft[ids]).squeeze(-1).masked_fill(~mask[ids], -1000)
            out[:, -1] = 0
            error = loss(out, goal[ids])
            opt.zero_grad(set_to_none=True)
            error.backward()
            opt.step()
        if epoch in (0, epochs // 2, epochs - 1):
            with torch.inference_mode():
                out = net(ft).squeeze(-1).masked_fill(~mask, -1000)
                out[:, -1] = 0
                curve.append(
                    {
                        "epoch": epoch + 1,
                        "field_loss": round(float(loss(out, goal)), 6),
                        "correct": int((out.argmax(1) == goal).sum()),
                    }
                )
    # The silhouette classifier sees all foreground regions, including icons
    # serving as distractors, as well as perturbed dark and light shapes.
    a = torch.from_numpy(arrows)
    ay = torch.from_numpy(arrow_y)
    net2 = nn.Sequential(nn.Linear(SIDE * SIDE, 20), nn.SiLU(), nn.Linear(20, 4))
    opt2 = optimizer("shira", net2.parameters(), 0.013)
    for epoch in range(72):
        for idx in np.array_split(rng.permutation(len(a)), 6):
            pixels = a[idx]
            noisy = (pixels + torch.randn_like(pixels) * 0.085).clamp(0, 1)
            err = loss(net2(noisy), ay[idx])
            opt2.zero_grad(set_to_none=True)
            err.backward()
            opt2.step()

    def arr(v):
        return v.detach().numpy().copy()

    weights = {
        "fw": arr(net[0].weight.T),
        "fb": arr(net[0].bias),
        "fh": arr(net[2].weight[0]),
        "aw": arr(net2[0].weight.T),
        "ab": arr(net2[0].bias),
        "ah": arr(net2[2].weight.T),
        "ac": arr(net2[2].bias),
    }
    np.savez(output, version=FORMAT, **weights)
    summary = {
        "seed": seed,
        "optimizer": "shira",
        "epochs": epochs,
        "field_examples": len(samples),
        "field_absent": sum(j == -1 for _, j in samples),
        "field_curve": curve,
        "arrow_epochs": 72,
        "arrow_components": len(a),
        "arrows": narr,
        "classes": np.bincount(arrow_y).tolist(),
        "arrow_correct": int((net2(a).argmax(1) == ay).sum()),
        "missed_proposals": missed,
        "parameters": sum(v.size for v in weights.values()),
    }
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, default=MODELS / "window_control.npz")
    p.add_argument("--existing", action="store_true")
    a = p.parse_args()
    root = a.work.resolve() / "train"
    if not a.existing:
        root.mkdir(parents=True, exist_ok=False)
        exe = compile_fixture(root)
        run(exe, root, "train", 64)
    result = fit(root, a.output)
    (a.work / "training.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
