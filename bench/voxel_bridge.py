"""Train the native footbridge controller on the Rust simulator's RGB crops."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from scripts.train_voxel import INPUT, PATCH, ROW, decode, encode, head, prepare, rates

SHAPES = ((INPUT, 32, 16, 4), (11, 32, 24, 4), (11, 24, 12, 1), (72, 24, 12, 1))
LABELS = ("background", "bundle", "joint", "beacon")


def geometry(rows, label):
    one_hot = fn.one_hot(label, 4)[:, 1:].float()
    x = torch.cat([rows[:, PATCH:INPUT], one_hot], 1)
    absolute = x.clone()
    absolute[:, :2] = x[:, :2].abs()
    return x, absolute


class Bridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.recognize, self.steer, self.engage, self.level = map(head, SHAPES)

    def loss(self, objects, bands, weighted):
        x = objects[:, :INPUT]
        patch = x[:, :PATCH]
        patch *= 1.0 + torch.randn(len(x), 1) * 0.045
        patch += torch.randn(len(x), 1) * 0.038 + torch.randn_like(patch) * 0.011
        patch.clamp_(-1.0, 1.0)
        y = objects[:, INPUT:]
        kind = y[:, 0].long()
        geo, absolute = geometry(objects, kind)
        pos = kind > 0
        action = self.steer(geo[pos])
        answer = y[pos]
        loss = fn.cross_entropy(self.recognize(x), kind)
        loss += 15 * fn.smooth_l1_loss(action[:, :2], answer[:, 1:3], beta=0.02)
        loss += 2.4 * fn.smooth_l1_loss(action[:, 2], answer[:, 3], beta=0.05)
        loss += 2 * fn.smooth_l1_loss(action[:, 3], answer[:, 4], beta=0.07)
        loss += fn.binary_cross_entropy_with_logits(
            self.engage(absolute[pos]).flatten(), answer[:, 5], pos_weight=weighted
        )
        loss += 5 * fn.smooth_l1_loss(
            self.level(bands[:, :72]).flatten(), bands[:, 72], beta=0.035
        )
        return loss

    @torch.inference_mode()
    def evaluate(self, objects, bands):
        labels = objects[:, INPUT:]
        truth = labels[:, 0].long()
        conf, category = self.recognize(objects[:, :INPUT]).softmax(1).max(1)
        category = torch.where(conf >= 0.82, category, 0)
        geo, absolute = geometry(objects, category)
        pred = self.steer(geo)
        valid = (truth > 0) & (category == truth)
        ready = (category > 0) & (self.engage(absolute).flatten().sigmoid() >= 0.68)
        err = (pred[valid, :2] - labels[valid, 1:3]).abs().rad2deg()
        level_err = (self.level(bands[:, :72]).flatten() - bands[:, 72]).abs().rad2deg()
        matrix = torch.bincount(truth * 4 + category, minlength=16).view(4, 4)
        result = {
            "views": len(bands),
            "candidates": len(objects),
            "confusion_actual_predicted": matrix.tolist(),
            "accuracy": round(float((truth == category).float().mean()), 6),
            "navigation_valid_count": int(valid.sum()),
            "yaw_mae_deg": round(float(err[:, 0].mean()), 5),
            "pitch_mae_deg": round(float(err[:, 1].mean()), 5),
            "range_mae_m": round(
                float((pred[valid, 2].exp() - labels[valid, 3].exp()).abs().mean()) * 2.4,
                5,
            ),
            "advance_mae": round(float((pred[valid, 3] - labels[valid, 4]).abs().mean()), 5),
            "level_mae_deg": round(float(level_err.mean()), 5),
            **rates(ready, labels[:, 5] > 0, "engage"),
        }
        for i, name in enumerate(LABELS[1:], 1):
            result.update(rates(category == i, truth == i, name))
        return result

    @torch.inference_mode()
    def export(self, probe, bands):
        blob = encode(*self.children())
        vec = np.frombuffer(blob, "<f4")
        offset = 0
        geo, absolute = geometry(probe, probe[:, INPUT].long())
        inputs = [probe[:, :INPUT], geo, absolute, bands[:, :72]]
        delta = 0.0
        for layer, spec, x in zip(self.children(), SHAPES, inputs, strict=True):
            actual, offset = decode(vec, offset, spec, x.numpy())
            delta = max(delta, float(np.abs(actual - layer(x).numpy()).max()))
        assert delta < 0.001 and len(vec) == offset
        return blob, delta


def train(folder, epochs, seed, output, report):
    start, rows, indices, val, test = prepare(folder / "objects.f32", epochs, seed, ROW)
    levels = int(rows[:, -1].max()) + 1
    profile = folder / "horizon.f32"
    if profile.stat().st_size != 74 * 4 * 48 * levels:
        raise ValueError("incorrect horizon dimensions")
    h = torch.from_numpy(np.fromfile(profile, "<f4").reshape(-1, 74))
    if not torch.isfinite(h).all():
        raise ValueError("invalid bands")
    train_h, val_h, test_h = torch.tensor_split(
        h, [48 * (levels * 8 // 10), 48 * (levels * 9 // 10)]
    )
    model = Bridge()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.006)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0004)
    batch = 512
    n_steps = (len(indices) + batch - 1) // batch
    weighted = torch.tensor([2.8])
    minimum = float("inf")
    best = None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = indices[torch.randperm(len(indices))]
        horizon_order = torch.randperm(len(train_h))
        for oi, hi in zip(shuffled.tensor_split(n_steps), horizon_order.tensor_split(n_steps)):
            loss = model.loss(rows[oi], train_h[hi], weighted)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        model.eval()
        metrics = model.evaluate(val, val_h)
        cost = 1200 * (1 - metrics["accuracy"]) + 3 * metrics["level_mae_deg"]
        cost += 12 * (metrics["yaw_mae_deg"] + metrics["pitch_mae_deg"])
        cost += 112 * (metrics["advance_mae"] + metrics["range_mae_m"] / 4)
        cost += metrics["engage_false_positives"] + metrics["engage_missed"]
        if cost < minimum:
            minimum = cost
            best = copy.deepcopy(model.state_dict())
            chosen = epoch
        if epoch in (1, epochs) or epoch % 10 == 0:
            history.append({"epoch": epoch, "validation_cost": round(cost, 4), **metrics})
            print(epoch, round(cost, 2), metrics["accuracy"], metrics["range_mae_m"], flush=True)
    model.load_state_dict(best)
    blob, delta = model.export(val[:384], val_h[:384])
    summary = {
        "renderer_seed": "073c83d1",
        "labels": LABELS,
        "shapes": SHAPES,
        "seed": seed,
        "epochs": epochs,
        "best_validation_epoch": chosen,
        "worlds": levels,
        "worlds_split": [len(t) // 48 for t in (train_h, val_h, test_h)],
        "training_candidates": len(indices),
        "views": len(h),
        "candidates": len(rows),
        "history": history,
        "validation": model.evaluate(val, val_h),
        "test": model.evaluate(test, test_h),
        "cpu_threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "train_seconds": round(time.monotonic() - start, 3),
        "float32": len(blob) // 4,
        "archive_max_error": delta,
        "sha256": hashlib.sha256(blob).hexdigest(),
    }
    print(json.dumps(summary["test"]), flush=True)
    output.write_bytes(blob)
    report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--seed", type=int, default=67171)
    parser.add_argument("--output", type=Path, default=Path("data/voxel_bridge.bin"))
    parser.add_argument("--report", type=Path, default=Path("bench/voxel_bridge_train.json"))
    args = parser.parse_args()
    train(args.samples, args.epochs, args.seed, args.output, args.report)
