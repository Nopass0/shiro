"""Learn a small joint verifier on existing author-disjoint training photos only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from bench.window_photo import MODELS, overlay
from scripts.open_puzzles import ROOT, digest
from shira.panel import SIZE, Estimate, Panel, decode, mask_iou
from shira.window_panel import FORMAT, HIDDEN, WIDTH, candidates

SOURCES = (
    ("panel_tune", "panel_training_sources"),
    ("panel_more", "panel_more_sources"),
)
FORMS = Path("data/window-select")


def original():
    files = []
    groups = {"train": set(), "validation": set()}
    for label, credits in SOURCES:
        data = json.loads(Path("data", label + ".json").read_text("utf8"))
        records = json.loads(Path("reports", credits + ".json").read_text("utf8"))[
            "credits"
        ]
        for key, entry in sorted(records.items()):
            pts = data[key][1] if label == "panel_more" else data[key]
            q = (
                (np.float32(pts).reshape(4, 2) / np.float32(SIZE))
                if isinstance(pts, list)
                else None
            )
            groups[entry["split"]].add(entry["url"].split("/")[4].casefold())
            files.append((key, entry, q))
    if (
        len({k for k, _, _ in files}) != len(files)
        or groups["train"] & groups["validation"]
    ):
        raise ValueError("photographer or image overlap")
    for key, entry, q in files:
        buf = (ROOT / (key + ".jpg")).read_bytes()
        if digest(buf) != entry["sha256"]:
            raise ValueError("photo digest mismatch")
        yield (
            key,
            entry["split"],
            cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR),
            q,
        )


def forms():
    bank = {"train": [], "validation": []}
    for folder in (FORMS / "nt", FORMS / "wine"):
        splits = json.loads((folder / "training.json").read_text("utf8"))["splits"]
        for split in ("train", "dev"):
            for page in splits[split]:
                path = folder / f"{split}{page['page']:03d}.png"
                if digest(path.read_bytes()) != page["sha256"]:
                    raise ValueError("form digest mismatch")
                bank["validation" if split == "dev" else split].append(
                    cv2.imread(str(path))
                )
    return bank


def variants(photo, q, bank, rng):
    yield "original", photo, q
    flipped = cv2.flip(photo, 1)
    mirror = q[[1, 0, 3, 2]].copy() if q is not None else None
    if mirror is not None:
        mirror[:, 0] = 1 - mirror[:, 0]
    yield "mirrored", flipped, mirror
    if q is None:
        return
    h, w = photo.shape[:2]
    trim = rng.uniform(0.16, 0.39)
    x, y = np.round((q.min(0) * (1 - trim) + q.max(0) * trim) * [w - 1, h - 1]).astype(
        int
    )
    r, b = np.round((q.max(0) * (1 - trim) + q.min(0) * trim) * [w - 1, h - 1]).astype(
        int
    )
    for cut in [photo[:, x:], photo[y:, :], photo[:, :r], photo[:b, :]]:
        if min(cut.shape[:2]) >= 120:
            yield "clipped", cut, None
    for v in range(3):
        screen = bank[int(rng.integers(len(bank)))].copy()
        if v == 1:
            screen = 255 - screen
        elif v == 2:
            # Different strip colors, extents and alignment on every photo.
            h = round(rng.uniform(0.035, 0.26) * len(screen))
            if rng.random() < 0.5:
                screen[:h] = rng.integers(0, 130, (3,))
            else:
                screen[-h:] = rng.integers(0, 130, (3,))
        bg, quad = (flipped, mirror) if v == 1 else (photo, q)
        frame = overlay(bg, quad, screen)
        yield ("form", "inverted", "strip")[v], frame, quad


def errors(qq, q):
    if q is None:
        return np.full(len(qq), 1000, np.float32)
    return np.linalg.norm((qq - q) * np.float32(SIZE), axis=2).max(1)


def collect(cache, seed):
    cv2.setNumThreads(1)
    net = Panel(MODELS / "panel.onnx")
    bank = forms()
    rng = np.random.default_rng(seed)
    features = []
    cost = []
    base = []
    page = []
    split = []
    aug = []
    original_labels = []
    stats = Counter()
    for i, (_, group, photo, q) in enumerate(original()):
        stats[group + ("_positive" if q is not None else "_absent")] += 1
        for mode, frame, target in variants(photo, q, bank[group], rng):
            z = net.maps(frame)
            p, mass = decode(z)
            est = Estimate(p, mask_iou(p, z[4] > 0), float(mass.min()))
            quads, x = candidates(frame, z)
            if not np.isfinite(x).all() or x.shape[1] != WIDTH:
                raise ValueError("features")
            features.append(x)
            cost.append(errors(quads, target))
            base.append([float(est.trusted()), float(errors(p[None], target)[0])])
            page.append(np.full(len(x), len(split), np.int32))
            split.append(group)
            aug.append(mode)
            original_labels.append(target is not None)
        if not i % 35:
            print("source", i, sum(map(len, features)), flush=True)
    print(stats, flush=True)
    np.savez_compressed(
        cache,
        x=np.concatenate(features),
        cost=np.concatenate(cost),
        page=np.concatenate(page),
        base=np.array(base),
        split=np.array(split),
        aug=np.array(aug),
        present=np.array(original_labels),
        stats=json.dumps(stats),
    )


def fit(cache, output, seed=907, epochs=17):
    import torch
    from torch import nn

    from shira.optim import optimizer
    from shira.window_panel import scores

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    with np.load(cache, allow_pickle=False) as f:
        x = f["x"]
        cost = f["cost"]
        page = f["page"]
        base = f["base"]
        train = f["split"] == "train"
        aug = f["aug"]
        present = f["present"]
        stats = json.loads(f["stats"].item())
    train_idx = np.flatnonzero(train[page])
    mean = x[train_idx].mean(0)
    scale = 1.0 / np.clip(x[train_idx].std(0), 0.06, None)
    values = torch.from_numpy(((x - mean) * scale).clip(-6, 6))
    quality = np.clip((20.0 - cost) / 14.0, 0.0, 1.0)
    target = torch.from_numpy(quality)
    model = nn.Sequential(nn.Linear(WIDTH, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, 1))
    opt = optimizer("shira", model.parameters(), 0.008)
    objective = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([7.0]))
    report = {
        "seed": seed,
        "epochs": epochs,
        "sources": stats,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_candidates": len(train_idx),
        "train_frames": int(train.sum()),
        "curve": [],
    }
    for epoch in range(epochs):
        for idx in np.array_split(rng.permutation(train_idx), 48):
            pred = model(values[idx] + torch.randn_like(values[idx]) * 0.035).squeeze(1)
            loss = objective(pred, target[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in (0, 4, 10, 20, epochs - 1):
            valid = (~train)[page]
            with torch.inference_mode():
                err = objective(model(values[valid]).squeeze(1), target[valid])
            report["curve"].append([epoch + 1, round(err.item(), 6)])
    a, b, c, d = [p.detach().numpy().copy() for p in model.parameters()]
    weights = {
        "mean": mean,
        "scale": scale,
        "w": a.T,
        "b": b,
        "head": c[0],
        "bias": np.array(d[0]),
    }
    conf = scores(weights, x)
    winner = np.full(len(train), -1, dtype=int)
    order = np.argsort(conf)
    for idx in order:
        winner[page[idx]] = idx
    score = np.where(winner < 0, 0.0, conf[winner])
    distance = np.where(winner < 0, 1000.0, cost[winner])

    def summary(mask, used, dist):
        return {
            "total": int(mask.sum()),
            "visible": int(present[mask].sum()),
            "accepted": int((used & mask).sum()),
            "good_8": int((used & mask & (dist < 8)).sum()),
            "good_16": int((used & mask & (dist < 16)).sum()),
            "bad_24": int((used & mask & (dist >= 24)).sum()),
            "absent": int((used & mask & ~present).sum()),
        }

    mask = ~train
    report["base"] = summary(mask, base[:, 0] > 0, base[:, 1])
    report["thresholds"] = {}
    for threshold in [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97]:
        report["thresholds"][str(threshold)] = summary(
            mask, score >= threshold, distance
        )
    threshold = 0.90
    weights.update(version=FORMAT, threshold=np.float32(threshold))
    report.update(
        threshold=threshold,
        original=summary(mask & (aug == "original"), score >= threshold, distance),
    )
    np.savez_compressed(output, **weights)
    print(json.dumps(report, ensure_ascii=False))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--seed", type=int, default=907)
    p.add_argument("--output", type=Path, default=MODELS / "window_panel.npz")
    p.add_argument("--fit-only", action="store_true")
    a = p.parse_args()
    if not a.fit_only:
        collect(a.cache, a.seed)
    fit(a.cache, a.output, a.seed)
