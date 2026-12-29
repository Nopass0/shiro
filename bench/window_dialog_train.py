"""Fit two compact visual scorers on self-rendered train dialogs only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from bench.window_dialog import (
    MODELS,
    ROOT,
    Target,
    export_training,
    missing,
)
from shira.optim import optimizer
from shira.window_control import (
    DIRECTIONS,
    FORMAT,
    SIDE,
    WIDTH,
    ControlScorer,
    WindowControl,
    field_features,
    symbols,
)
from shira.window_point import WindowPoint
from shira.window_text import Cue


def read_export(folder, split):
    """Restrict fitting to the fixture's train cells. Validate all file digests."""
    if split not in ("train", "dev"):
        raise ValueError("Only train and dev examples are allowed")
    metadata = json.loads((folder / "training.json").read_text(encoding="utf-8"))
    count = 64 if split == "train" else 20
    cells = metadata["splits"][split]
    if (
        metadata["version"] != 1
        or len(cells) != count
        or set(metadata["splits"]) != {"train", "dev"}
    ):
        raise ValueError("Invalid training partition")
    for i, page in enumerate(cells):
        path = folder / f"{split}{i:03d}.png"
        buf = path.read_bytes()
        if page["page"] != i or hashlib.sha256(buf).hexdigest() != page["sha256"]:
            raise ValueError("Invalid fixture image")
        im = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
        if (
            im is None
            or not 200 <= im.shape[0] <= 930
            or not 320 <= im.shape[1] <= 1290
        ):
            raise ValueError("Invalid fixture dimensions")
        targets = [Target(**row) for row in page["controls"]]
        if not 8 <= len(targets) <= 11 or any(
            t.page != i or t.index != j for j, t in enumerate(targets)
        ):
            raise ValueError("Invalid control manifest")
        yield im, targets


def edit_index(engine, frame):
    from shira.window_features import Frame, small_captions
    from shira.window_control import edit_boxes

    h, w = frame.shape[:2]
    labels = engine.reader(frame, lambda: False)
    labels += small_captions(engine.reader.reader, frame, labels)
    return Frame((w, h), labels, [], edit_boxes(frame))


def examples(folders):
    engine = WindowPoint(MODELS)
    x_arrow, y_arrow = [], []
    fields = []
    missed = 0
    arrows = 0
    for frame, tasks in (
        item for folder in folders for item in read_export(folder, "train")
    ):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        indexed = edit_index(engine, frame)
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


def procedural(n, seed):
    """Vary arrowhead length and shaft thickness beyond both icon sets."""
    rng = np.random.default_rng(seed)
    x, y = [], []
    side = SIDE * 4
    for j in range(n):
        length = int(rng.integers(side // 3, 3 * side // 4))
        center = side // 2 + int(rng.integers(-2, 3))
        radius = int(rng.integers(4, 14))
        poly = np.asarray(
            [
                (0, center),
                (length, 0),
                (length, center - radius),
                (side - 1, center - radius),
                (side - 1, center + radius),
                (length, center + radius),
                (length, side - 1),
            ],
            np.int32,
        )
        mask = np.zeros((side, side), np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        tile = cv2.resize(mask, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        # Include the fourth direction as a hard negative.
        for k, shape in enumerate((tile, np.fliplr(tile), tile.T, np.flipud(tile.T))):
            x.append(shape.flatten())
            y.append(k)
    # Letter contours frequently resemble arrows without their surrounding
    # caption. Learn to reject isolated glyphs at a range of stroke widths.
    for scale in (0.52, 0.68, 0.83):
        for thickness in (1, 2):
            panel = np.full((130, 710, 3), 240, np.uint8)
            for pos, line in enumerate(
                (
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                    "abcdefghijklmnopqrstuvwxyz",
                    "0123456789(){}[]?!+&",
                )
            ):
                for col, ch in enumerate(line):
                    cv2.putText(
                        panel,
                        ch,
                        (4 + 26 * col, 29 + 38 * pos),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        scale,
                        (8, 8, 8),
                        thickness,
                        cv2.LINE_AA,
                    )
            for tile in symbols(panel)[1]:
                x.append(np.rint(255 * tile))
                y.append(3)
    return np.asarray(x, np.float32) / 255, np.asarray(y, np.int64)


def fit(folders, output, seed=147, epochs=120):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    samples, arrows, arrow_y, missed, narr = examples(folders)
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
    extras, extra_y = procedural(96, seed)
    a = torch.from_numpy(np.concatenate([arrows, extras]))
    ay = torch.from_numpy(np.concatenate([arrow_y, extra_y]))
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
        "arrow_components": len(arrow_y),
        "arrow_augmented": len(extra_y),
        "arrows": narr,
        "classes": np.bincount(arrow_y).tolist(),
        "arrow_correct": int((net2(a).argmax(1) == ay).sum()),
        "missed_proposals": missed,
        "parameters": sum(v.size for v in weights.values()),
    }
    print(json.dumps(summary))
    return summary


def validate(folder, weights):
    engine = WindowControl(MODELS)
    engine.scorer = ControlScorer(weights)
    result = {
        key: dict(n=0, hits=0, offered=0, correct=0)
        for key in ("arrow", "input", "button")
    }
    absent = 0
    for frame, tasks in read_export(folder, "dev"):
        for task in tasks:
            kind = "input" if task.entry else task.kind
            row = result[kind]
            hint = engine.suggest(frame, task.instruction(), threshold=0)
            offered = (
                hint is not None and hint.confidence >= engine.base.scorer.threshold
            )
            passed = hint is not None and task.contains(hint.point)
            row["n"] += 1
            row["hits"] += int(passed)
            row["offered"] += int(offered)
            row["correct"] += int(passed and offered)
        for q in missing(any("А" <= c <= "я" for c in tasks[-1].label), "dev"):
            absent += int(engine.suggest(frame, q) is not None)
    result["absent_offered"] = absent
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, default=MODELS / "window_control.npz")
    p.add_argument("--native", type=Path, default=ROOT / "data/window-control/nt")
    p.add_argument("--wine", type=Path, default=ROOT / "data/window-control/wine")
    p.add_argument(
        "--render",
        action="store_true",
        help="Generate a new local train/dev export in --work",
    )
    a = p.parse_args()
    work = a.work.resolve()
    work.mkdir(exist_ok=True, parents=True)
    wine = a.wine
    if a.render:
        wine = work / "wine"
        export_training(wine)
    sources = {"Wine": wine, "Windows": a.native}
    result = fit(list(sources.values()), a.output)
    result["dev"] = {
        name: validate(folder, a.output) for name, folder in sources.items()
    }
    result["source"] = {
        name: hashlib.sha256(
            (folder / "training.json").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for name, folder in sources.items()
    }
    print(json.dumps(result["dev"]))
    (work / "fit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
