"""Joint prediction of quiet duration, pitch reset and level jumps in Russian.

The model is small enough for a single-device CPU trial. The frozen
synthesizer supplies only predictions. A separate source clock is used for
targets from the training utterances. Direct takes and validation recordings
do not enter training or normalisation.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from time import monotonic

import numpy as np

from bench.voice_clock import ROOT, digest
from bench.voice_gaps_data import load
from bench.voice_gaps_features import extract
from bench.voice_links import save
from shira.mel_boundaries import Boundaries
from shira.mel_emphasis import SOURCE

SEED = 131808
DIM = 14
SCALES = np.array([10, 3, 4], "f")
COMPONENTS = ["quiet_frames", "pitch_jump_st", "power_jump_db"]


def build(a):
    path = a.base / "voice_boundaries.npz"
    net = Boundaries.load(path, SOURCE)
    if net is None:
        raise ValueError("missing cl15 word boundary model")
    desc = {
        "gaps": digest(a.cache),
        "tracks": digest(a.tracks),
        "boundaries": digest(path),
        "source": SOURCE,
    }
    if a.samples.is_file():
        with np.load(a.samples, allow_pickle=False) as f:
            sample = dict(f)
        if any(sample.get(k) != v for k, v in desc.items()):
            raise ValueError("mismatched gap observations")
        return sample, desc
    samples = []
    start = monotonic()
    for i, split, text, style, item, ref in load(a.cache, a.tracks, a.root):
        for x, y, z, g, p in extract(net, style, text, item, ref):
            samples.append((i, split, x, y, z, g.mark, p))
        if i % 500 == 0:
            print(i, len(samples), round(monotonic() - start), flush=True)
    j, tag, x, y, z, g, p = zip(*samples, strict=True)
    sample = {
        "utt": np.array(j),
        "split": np.array(tag),
        "x": np.stack(x),
        "target": np.stack(y),
        "base": np.stack(z),
        "mark": np.array(g),
        "evidence": np.array(p, "f"),
    }
    np.savez(a.samples, **sample, **desc)
    return sample, desc


def target(rows):
    y = rows["target"]
    z = rows["base"]
    goals = y[:, [0, 7, 8]].copy()
    goals[:, 0] = np.minimum(goals[:, 0], 48)
    raw = z[:, [0, 7, 8]].copy()
    ok = np.ones_like(goals)
    ok[:, 1:] = (y[:, 2] * z[:, 2])[:, None]
    return goals, raw, ok


def fit(data, mode, steps):
    import torch
    import torch.nn.functional as fn
    from torch import nn

    from shira.optim import ShiraStep

    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    tr = data["split"] == "train"
    x = data["x"][tr].astype("f")
    goals, raw, ok = target(data)
    y = goals[tr] / SCALES
    init = raw[tr] / SCALES
    w = ok[tr]
    classes = data["mark"][tr]
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 0.15)
    X = torch.tensor(np.clip((x - mean) / scale, -3, 3), dtype=torch.float32)
    Y = torch.tensor(y)
    W = torch.tensor(w)
    initial = torch.tensor(init)
    layer = nn.Sequential(nn.Linear(x.shape[1], DIM), nn.Tanh(), nn.Linear(DIM, 3))
    if mode == "residual":
        with torch.no_grad():
            layer[-1].weight.zero_()
            layer[-1].bias.zero_()
    optimizer = ShiraStep(layer.parameters(), lr=0.0033, weight_decay=0.012, cap=0.86)
    groups = [
        np.flatnonzero(classes == " "),
        np.flatnonzero(classes == ","),
        np.flatnonzero(np.isin(classes, list(".!?"))),
    ]
    if not all(len(g) for g in groups):
        raise ValueError("incomplete training set")
    losses = []
    for j in range(steps):
        idx = np.concatenate(
            [rng.choice(g, s) for g, s in zip(groups, (192, 96, 64), strict=True)]
        )
        xj = X[idx]
        pred = layer(xj)
        if mode == "residual":
            pred += initial[idx]
        loss = (
            W[idx] * fn.smooth_l1_loss(pred, Y[idx], beta=0.47, reduction="none")
        ).sum() / W[idx].sum()
        if mode == "branch":
            # Preserve low false-positive rate at the long-pause boundary.
            mask = classes[idx] == " "
            long = (Y[idx, 0] >= 0.8).float()
            logit = (pred[:, 0] - 0.8) * 4
            loss = loss + 0.21 * fn.binary_cross_entropy_with_logits(
                logit[mask], long[mask]
            )
        if j % 100 == 0:
            losses.append(float(loss.detach()))
        optimizer.param_groups[0]["lr"] = (
            0.0033
            * min(1, (j + 6) / 42)
            * (0.2 + 0.8 * 0.5 * (1 + np.cos(np.pi * j / steps)))
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(layer.parameters(), 0.93)
        optimizer.step()
    state = {key: t.detach().numpy().copy() for key, t in layer.state_dict().items()}
    return {"mean": mean, "scale": scale, **state}, losses


def apply(params, features, base, mode):
    x = np.clip((features - params["mean"]) / params["scale"], -3, 3)
    hidden = np.tanh(x @ params["0.weight"].T + params["0.bias"])
    y = hidden @ params["2.weight"].T + params["2.bias"]
    values = y * SCALES
    if mode == "residual":
        values += base
    values[:, 0] = np.clip(values[:, 0], 0, 48)
    return values


def evaluate(data, arms):
    y, base, valid = target(data)
    stats = {}
    for split in ("train", "valid", "direct"):
        flags = split == data["split"]
        report = {}
        mark = data["mark"]
        for name, choose in {
            "all": np.ones(len(y), bool),
            "space": mark == " ",
            "comma": mark == ",",
            "stop": np.isin(mark, list(".!?")),
            "long_space": (mark == " ") & (base[:, 0] >= 9),
            "abrupt_pitch": abs(base[:, 1]) > 4,
            "weak_comma": (mark == ",") & (base[:, 0] <= 6),
        }.items():
            keep = flags & choose
            if not keep.any():
                continue
            quality = valid[keep]
            row = {
                "gaps": int(keep.sum()),
                "phrases": len(np.unique(data["utt"][keep])),
                "voiced_pairs": int(quality[:, 1].sum()),
                "mae": {},
                "signed_error": {},
                "target_mean": np.round(
                    (y[keep] * quality).sum(0) / np.maximum(1, quality.sum(0)), 5
                ).tolist(),
            }
            for method, values in arms.items():
                delta = (values[keep] - y[keep]) * quality
                for key, val in [("mae", np.abs(delta)), ("signed_error", delta)]:
                    row[key][method] = np.round(
                        val.sum(0).astype(float) / np.maximum(1, quality.sum(0)), 5
                    ).tolist()
            report[name] = row
        stats[split] = report
    return stats


def run(a):
    data, desc = build(a)
    print("features", data["x"].shape, flush=True)
    if a.prepare:
        return
    _, base, _ = target(data)
    arms = {"prior": base}
    results = {}
    archive = {}
    for mode in ("direct", "residual", "branch"):
        start = monotonic()
        w, history = fit(data, mode, a.steps)
        arms[mode] = apply(w, data["x"], base, mode)
        checksum = hashlib.sha256(
            b"".join(w[k].tobytes() for k in sorted(w))
        ).hexdigest()
        results[mode] = {"loss_100": history, "weights": checksum}
        archive.update({mode + "_" + k: v for k, v in w.items()})
        print(mode, round(monotonic() - start), history[-2:], flush=True)
    metrics = evaluate(data, arms)
    report = dict(
        **desc,
        manifest=digest(a.root / "cl15/report.json"),
        seed=SEED,
        steps=a.steps,
        optimizer="ShiraStep",
        columns=COMPONENTS,
        hidden=DIM,
        features=int(data["x"].shape[-1]),
        params=sum(w[k].size for k in w if k not in ("mean", "scale")),
        metrics=metrics,
        training=results,
    )
    save(a.out, report)
    np.savez(a.weights, **archive)
    for split in ("valid", "direct"):
        for category, row in metrics[split].items():
            print(split, category, row["gaps"], row["mae"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/voice_gaps_fit.json"))
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--steps", type=int, default=1700)
    run(p.parse_args())


if __name__ == "__main__":
    main()
