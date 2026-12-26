"""Train the CPU RGB pilot of the local Light Islands simulator from rendered play."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

PATCH = 12 * 12 * 3
GEOMETRY = 8
INPUT = PATCH + GEOMETRY
ROW = INPUT + 8
HORIZON = (72, 24, 8, 1)
LAYERS = ((PATCH, 24, 8, 1), (GEOMETRY, 24, 16, 4), (GEOMETRY, 16, 8, 1))


def head(spec):
    layers = []
    for i, (a, b) in enumerate(itertools.pairwise(spec)):
        if i:
            layers.append(nn.ReLU())
        layers.append(nn.Linear(a, b))
    return nn.Sequential(*layers)


class Pilot(nn.Module):
    def __init__(self):
        super().__init__()
        self.identify, self.fly, self.select = map(head, LAYERS)

    def outputs(self, row):
        geo = row[:, PATCH:INPUT]
        absolute = torch.cat((geo[:, :2].abs(), geo[:, 2:]), dim=1)
        return (
            self.identify(row[:, :PATCH]).flatten(),
            self.fly(geo),
            self.select(absolute).flatten(),
        )

    def binary(self):
        return encode(self.identify, self.fly, self.select)


def encode(*networks):
    result = []
    for net in networks:
        for layer in net:
            if isinstance(layer, nn.Linear):
                result.append(layer.bias.detach().numpy())
                result.append(layer.weight.detach().numpy().T.flatten())
    return np.concatenate(result).astype("<f4").tobytes()


def decode(data, point, spec, x):
    for index, (a, b) in enumerate(itertools.pairwise(spec)):
        bias = data[point : point + b]
        point += b
        w = data[point : point + a * b].reshape(a, b)
        point += a * b
        x = x @ w + bias
        if index + 2 < len(spec):
            x = np.maximum(x, 0)
    return x, point


def archive_check(blob, net, probe):
    data = np.frombuffer(blob, "<f4")
    point = 0
    out = []
    geo = probe[:, PATCH:INPUT].numpy()
    absolute = geo.copy()
    absolute[:, :2] = np.abs(absolute[:, :2])
    for spec, x in zip(LAYERS, [probe[:, :PATCH].numpy(), geo, absolute]):
        values, point = decode(data, point, spec, x)
        out.append(values)
    assert point == len(data)
    drift = max(
        float(np.abs(x.reshape(-1) - y.detach().numpy().reshape(-1)).max())
        for x, y in zip(out, net.outputs(probe))
    )
    assert drift < 0.001
    return drift


def rates(pred, actual, prefix):
    tp = int((pred & actual).sum())
    fp = int((pred & ~actual).sum())
    fn_count = int((~pred & actual).sum())
    return {
        prefix + "_precision": round(tp / max(1, tp + fp), 6),
        prefix + "_recall": round(tp / max(1, tp + fn_count), 6),
        prefix + "_false_positives": fp,
        prefix + "_missed": fn_count,
    }


@torch.inference_mode()
def assess(net, rows):
    net.eval()
    labels = rows[:, INPUT:]
    lamp = labels[:, 0] > 0.5
    identity, control, attempt = net.outputs(rows)
    accepted = identity.sigmoid() > 0.85
    select = accepted & (attempt.sigmoid() > 0.68)
    want = labels[:, 4] > 0.5
    delta = (control[lamp, :2] - labels[lamp, 1:3]).abs() * 180 / np.pi
    velocity = (control[lamp, 2] - labels[lamp, 3]).abs()
    distance = (control[lamp, 3].exp() * 4.2 - labels[lamp, 5]).abs()
    return {
        "worlds": int(labels[:, 7].unique().numel()),
        "views_with_proposals": int(labels[:, 6].unique().numel()),
        "candidates": len(rows),
        "lantern_candidates": int(lamp.sum()),
        **rates(accepted, lamp, "detection"),
        "yaw_mae_deg": round(float(delta[:, 0].mean()), 4),
        "pitch_mae_deg": round(float(delta[:, 1].mean()), 4),
        "yaw_p95_deg": round(float(delta[:, 0].quantile(0.95)), 4),
        "pitch_p95_deg": round(float(delta[:, 1].quantile(0.95)), 4),
        "speed_mae": round(float(velocity.mean()), 5),
        "range_mae_m": round(float(distance.mean()), 4),
        "activation_examples": int(want.sum()),
        **rates(select, want, "activation"),
    }


def prepare(experience, epochs, seed, width):
    if not 1 <= epochs <= 300 or experience.stat().st_size > 250_000_000:
        raise ValueError("training limits")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    start = time.monotonic()
    rows = torch.from_numpy(np.fromfile(experience, "<f4").reshape(-1, width))
    if not len(rows) or not torch.isfinite(rows).all():
        raise ValueError("invalid values")
    world = rows[:, -1].long()
    count = int(world.max()) + 1
    if count < 30:
        raise ValueError("too few worlds")
    val_index = count * 8 // 10
    test_index = count * 9 // 10
    train_idx = torch.argwhere(world < val_index).flatten()
    val = rows[(world >= val_index) & (world < test_index)]
    test = rows[world >= test_index]
    if not len(val) or not len(test):
        raise ValueError("incomplete split")
    return start, rows, train_idx, val, test


def train(experience, epochs, seed, destination, report):
    start, rows, train_idx, val, test = prepare(experience, epochs, seed, ROW)
    count = int(rows[:, -1].max()) + 1
    val_index = count * 8 // 10
    net = Pilot()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.007)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.0004
    )
    results = []
    best_cost = float("inf")
    best = None
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        net.train()
        for indices in train_idx[torch.randperm(len(train_idx))].split(384):
            x = rows[indices]
            labels = x[:, INPUT:]
            positive = labels[:, 0] > 0.5
            if not positive.any():
                continue
            patches = x[:, :PATCH]
            patches += torch.randn(len(x), 1) * 0.032
            patches += torch.randn_like(patches) * 0.009
            identity, control, select = net.outputs(x)
            target = labels[positive]
            action = control[positive]
            loss = fn.binary_cross_entropy_with_logits(identity, labels[:, 0])
            loss += 13 * fn.smooth_l1_loss(action[:, :2], target[:, 1:3], beta=0.025)
            loss += 2 * fn.smooth_l1_loss(action[:, 2], target[:, 3], beta=0.06)
            loss += 0.4 * fn.smooth_l1_loss(
                action[:, 3], (target[:, 5] / 4.2).log(), beta=0.08
            )
            loss += (
                fn.binary_cross_entropy_with_logits(select[positive], target[:, 4])
                * 0.7
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        metrics = assess(net, val)
        cost = (
            metrics["detection_false_positives"] * 4
            + metrics["detection_missed"]
            + metrics["activation_false_positives"] * 2
            + metrics["activation_missed"]
        )
        cost += 20 * (
            metrics["yaw_mae_deg"] + metrics["pitch_mae_deg"] + metrics["speed_mae"]
        )
        if cost < best_cost:
            best_cost = cost
            best = {k: v.detach().clone() for k, v in net.state_dict().items()}
            best_epoch = epoch
        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            results.append({"epoch": epoch, **metrics})
            print(json.dumps(results[-1]), flush=True)
    net.load_state_dict(best)
    net.eval()
    held = assess(net, test)
    blob = net.binary()
    drift = archive_check(blob, net, test[:512])
    details = {
        "training_source": "Independent RGB renders in voxel_experience, 36 views per world",
        "worlds": count,
        "training_worlds": val_index,
        "views": count * 36,
        "training_candidates": len(train_idx),
        "split": "by world, 80% train, 10% validation, 10% test",
        "epochs": epochs,
        "selected_epoch": best_epoch,
        "seed": seed,
        "threads": 1,
        "architecture": LAYERS,
        "parameters": len(blob) // 4,
        "weights_bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "export_max_abs_error": drift,
        "seconds": round(time.monotonic() - start, 2),
        "validation": assess(net, val),
        "test": held,
        "history": results,
    }
    save(destination, report, blob, details)


def save(destination, report, blob, details):
    destination.parent.mkdir(parents=True, exist_ok=True)
    next_file = destination.with_suffix(".tmp")
    next_file.write_bytes(blob)
    next_file.replace(destination)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in details.items() if k != "history"}), flush=True)


@torch.inference_mode()
def level_metrics(net, rows):
    net.eval()
    target = rows[:, -2]
    pred = net(rows[:, :-2]).flatten().clamp(-0.77, 0.77)
    diff = (pred - target).abs() * 180 / np.pi
    extremes = target.abs() > 0.65
    return {
        "views": len(rows),
        "pitch_mae_deg": round(float(diff.mean()), 4),
        "pitch_p95_deg": round(float(diff.quantile(0.95)), 4),
        "extreme_views": int(extremes.sum()),
        "extreme_sign_errors": int((extremes & (pred * target <= 0)).sum()),
        "extreme_pitch_mae_deg": round(float(diff[extremes].mean()), 4),
    }


def train_horizon(experience, epochs, seed, destination, report):
    start, rows, train_idx, val, test = prepare(
        experience, epochs, seed, HORIZON[0] + 2
    )
    model = head(HORIZON)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0004)
    best = None
    best_loss = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in train_idx[torch.randperm(len(train_idx))].split(192):
            x = rows[idx, :-2]
            x += torch.randn_like(x) * 0.004
            error = fn.smooth_l1_loss(model(x).flatten(), rows[idx, -2], beta=0.06)
            opt.zero_grad(set_to_none=True)
            error.backward()
            opt.step()
        schedule.step()
        metrics = level_metrics(model, val)
        if metrics["pitch_mae_deg"] < best_loss:
            best_loss = metrics["pitch_mae_deg"]
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            history.append({"epoch": epoch, **metrics})
    model.load_state_dict(best)
    blob = encode(model)
    decoded, point = decode(
        np.frombuffer(blob, "<f4"), 0, HORIZON, test[:, :-2].numpy()
    )
    drift = float(np.abs(decoded - model(test[:, :-2]).detach().numpy()).max())
    assert point == len(blob) // 4 and drift < 0.001
    details = {
        "training_source": "voxel_horizon_experience, horizontal bands of RGB frames",
        "worlds": int(rows[:, -1].max()) + 1,
        "views": len(rows),
        "training_views": len(train_idx),
        "split": "by world, 80% train, 10% validation, 10% test",
        "epochs": epochs,
        "selected_epoch": best_epoch,
        "seed": seed,
        "threads": 1,
        "architecture": HORIZON,
        "parameters": len(blob) // 4,
        "weights_bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "export_max_abs_error": drift,
        "seconds": round(time.monotonic() - start, 2),
        "validation": level_metrics(model, val),
        "test": level_metrics(model, test),
        "history": history,
    }
    save(destination, report, blob, details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("examples", type=Path)
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--seed", type=int, default=57123)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--horizon", action="store_true")
    args = parser.parse_args()
    name = "voxel_horizon" if args.horizon else "voxel"
    trainer = train_horizon if args.horizon else train
    trainer(
        args.examples,
        args.epochs,
        args.seed,
        args.out or Path(f"models/{name}.bin"),
        args.report or Path(f"reports/{name}_train.json"),
    )
