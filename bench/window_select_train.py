"""Train a local four-way glyph reader on two Win32 renderers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from bench.window_dialog import MODELS, ROOT, Target
from bench.window_select import (
    PARTITIONS,
    distractors,
    file_hash,
    fixture_id,
    instruction,
)
from shira.optim import optimizer
from shira.window_select import FORMAT, HIDDEN, ROLES, WIDTH, WindowSelect, components

SOURCES = {
    label: ROOT / "data/window-select" / folder
    for label, folder in (("Windows", "nt"), ("Wine", "wine"))
}


def read_export(path, split):
    if split not in dict(PARTITIONS):
        raise ValueError("No evaluation input accepted")
    record = json.loads((path / "training.json").read_text(encoding="utf-8"))
    pages = record["splits"][split]
    if (
        record["version"] != 1
        or record["fixture"] != fixture_id()
        or set(record["splits"]) != set(dict(PARTITIONS))
        or len(pages) != dict(PARTITIONS)[split]
    ):
        raise ValueError("Unexpected partition or generator")
    for i, row in enumerate(pages):
        image = path / f"{split}{i:03}.png"
        if row["page"] != i or file_hash(image) != row["sha256"]:
            raise ValueError("Invalid panel")
        pixels = cv2.imdecode(np.fromfile(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        tasks = [Target(**r) for r in row["controls"]]
        if pixels is None or pixels.size < 48_000 or len(tasks) != 10:
            raise ValueError("Missing samples")
        if any(t.page != i or t.index != j for j, t in enumerate(tasks)):
            raise ValueError("Invalid target")
        yield pixels, tasks


def examples():
    features, targets = [], []
    missing, total = 0, 0
    for path in SOURCES.values():
        for pixels, tasks in read_export(path, "train"):
            source = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
            for scale in (0.9, 1.0, 1.15, 1.25, 1.4):
                gray = cv2.resize(source, None, fx=scale, fy=scale)
                boxes, samples = components(gray)
                x, y, w, h = boxes.astype(np.float32).T
                labels = np.full(len(x), 3, np.int64)
                for item in tasks:
                    if item.kind not in ROLES:
                        continue
                    total += 1
                    l, t, r, b = np.array(item.box) * scale
                    cy = (t + b) / 2
                    cx = (l + r) / 2 if item.kind == "select" else l + 6.5 * scale
                    # When checked, an outer control and an inner check mark
                    # can form two distinct connected components.
                    matching = (np.abs(x + w / 2 - cx) < 3.1 * scale) & (
                        np.abs(y + h / 2 - cy) < 3.1 * scale
                    )
                    if not np.any(matching):
                        missing += 1
                        continue
                    j = np.argmax(w * h * matching)
                    labels[j] = ROLES.index(item.kind)
                features.append(samples)
                targets.append(labels)
    return np.concatenate(features), np.concatenate(targets), missing, total


def fit(path, seed=905, epochs=50):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, y, missing, total = examples()
    if missing > total * 0.01:
        raise ValueError(f"Too many missing proposals {missing}/{total}")
    x = torch.from_numpy(x)
    y = torch.from_numpy(y)
    model = nn.Sequential(nn.Linear(WIDTH, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, 4))
    opt = optimizer("shira", model.parameters(), 0.016)
    loss = nn.CrossEntropyLoss()
    curve = []
    for epoch in range(epochs):
        for idx in np.array_split(rng.permutation(len(y)), 16):
            batch = x[idx] + torch.randn_like(x[idx]) * 0.035
            err = loss(model(batch), y[idx])
            opt.zero_grad(set_to_none=True)
            err.backward()
            opt.step()
        if epoch in (0, epochs // 2, epochs - 1):
            with torch.inference_mode():
                out = model(x)
                curve.append(
                    {
                        "epoch": epoch + 1,
                        "loss": round(float(loss(out, y)), 6),
                        "correct": int((out.argmax(dim=1) == y).sum()),
                    }
                )

    def arr(value):
        return value.detach().numpy().copy()

    weights = {
        "weight": arr(model[0].weight.T),
        "bias": arr(model[0].bias),
        "head": arr(model[2].weight.T),
        "offset": arr(model[2].bias),
    }
    np.savez(path, version=FORMAT, **weights)
    return {
        "seed": seed,
        "epochs": epochs,
        "optimizer": "shira",
        "parameters": sum(w.size for w in weights.values()),
        "curve": curve,
        "classes": dict(zip((*ROLES, "other"), torch.bincount(y).tolist())),
        "components": len(y),
        "target_icons": total,
        "missed_components": missing,
        "sha256": file_hash(path),
        "inputs": {k: file_hash(p / "training.json") for k, p in SOURCES.items()},
    }


def validate(path, weights, verbose=False):
    engine = WindowSelect(MODELS, weights=weights)
    result = {kind: {"n": 0, "hits": 0, "offered": 0, "correct": 0} for kind in ROLES}
    absent = negative = 0
    for pixels, tasks in read_export(path, "dev"):
        for scale in (1, 1.25):
            frame = cv2.resize(pixels, None, fx=scale, fy=scale)
            for t in tasks:
                if t.kind not in ROLES:
                    continue
                query = instruction(t.kind, t.label, t.page + t.index)
                hint = engine.suggest(frame, query, threshold=0)
                ok = hint and t.contains(tuple(i / scale for i in hint.point))
                offered = bool(hint and hint.confidence >= engine.base.scorer.threshold)
                row = result[t.kind]
                row["n"] += 1
                row["hits"] += int(bool(ok))
                row["offered"] += int(offered)
                row["correct"] += int(bool(ok) and offered)
                if verbose and not (ok and offered):
                    print(
                        "miss",
                        path.name,
                        t.page,
                        scale,
                        t.kind,
                        t.label,
                        hint.point if hint else None,
                        round(hint.confidence, 3) if hint else None,
                    )
            for request in distractors(tasks, "dev"):
                absent += int(engine.suggest(frame, request) is not None)
                negative += 1
    result["absent"] = {"n": negative, "offered": absent}
    return result


def transfer(weights):
    """Other dev-only panel family with horizontal and vertical layouts."""
    from bench.window_dialog_train import read_export as dialog_export

    engine = WindowSelect(MODELS, weights=weights)
    result = {}
    for renderer in ("nt", "wine"):
        metrics = {"n": 0, "offered": 0, "correct": 0, "negative": 0, "false": 0}
        for image, targets in dialog_export(
            ROOT / "data/window-control" / renderer, "dev"
        ):
            for task in targets:
                if task.kind not in {"edit", "combo", "button"}:
                    continue
                for kind in ROLES:
                    hint = engine.suggest(image, instruction(kind, task.label))
                    if task.kind == "combo" and kind == "select":
                        metrics["n"] += 1
                        metrics["offered"] += int(hint is not None)
                        metrics["correct"] += int(
                            hint is not None and task.contains(hint.point)
                        )
                    else:
                        metrics["negative"] += 1
                        metrics["false"] += int(hint is not None)
        result[renderer] = metrics
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODELS / "window_select.npz")
    parser.add_argument(
        "--report", type=Path, default=ROOT / "reports/window-select-fit.json"
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    report = fit(args.output)
    print(json.dumps(report), flush=True)
    report["dev"] = {
        name: validate(path, args.output, args.verbose)
        for name, path in SOURCES.items()
    }
    print(json.dumps(report["dev"]))
    report["transfer_dev"] = transfer(args.output)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
