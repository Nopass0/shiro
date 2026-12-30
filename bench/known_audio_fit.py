"""Fit a hop scorer. Calibration and model choice use whole validation searches only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.known_audio_pairs import EVERY, KINDS, ROOT, SHIFT, SPAN
from shira.known_sound import WIDTH, Head


def read(root, split):
    with np.load(root / (split + ".npz"), allow_pickle=False) as data:
        meta, x = data["meta"], data["x"]
    assert x.shape == (len(meta), 23, WIDTH)
    return meta, x


def audit(data):
    meta, x = data
    return {
        "clips": len(np.unique(meta[:, 1])),
        "searches": len(meta),
        "sha": hashlib.sha256(meta.tobytes() + x.tobytes()).hexdigest(),
    }


def counts(meta, scores, cut):
    match = scores >= cut
    any_match = match.any(1)
    t = match.argmax(1)
    result = {}
    for k, word in enumerate(KINDS):
        mask = meta[:, 3] == k
        result[word] = [int((any_match & mask).sum()), int(mask.sum())]
    pos = meta[:, 3] < 3
    result["hits"] = [int(np.sum(pos & any_match)), int(pos.sum())]
    result["false"] = [int(np.sum(~pos & any_match)), int((~pos).sum())]
    delay = ((t + SPAN // EVERY) * SHIFT - meta[:, 5]) / 16
    delta = delay[pos & any_match]
    result["offset_ms"] = (
        np.round(np.percentile(delta, [5, 50, 95]), 1).tolist() if len(delta) else []
    )
    result["before_event"] = int((delta < -784).sum())
    return result


def calibration(meta, scores):
    # Strictly above all negative searches. Split by whole recording, not hop.
    m = scores[meta[:, 3] >= 3].max()
    return np.nextafter(np.float32(m), np.float32(2))


def reference(data, cuts=None):
    m, x = data
    report = {}
    for name, idx in (("timbre", 6), ("shape", 2), ("joint", 7)):
        score = x[:, :, idx]
        cut = calibration(m, score) if cuts is None else np.float32(cuts[name]["cut"])
        report[name] = {"cut": float(cut), **counts(m, score, cut)}
    return report


def fit(train, val, out, seed, variant):
    import torch
    import torch.nn.functional as F
    from torch import nn

    from shira.optim import ShiraStep

    mt, x = train
    mv, xv = val
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    pos = mt[:, 3] < 3
    near = abs(np.arange(x.shape[1])[None, :] - mt[pos, 4:5]) <= 1
    best = np.argmax(np.where(near, x[pos, :, 7], -2), axis=1)
    chosen = x[pos][np.arange(len(best)), best]
    neg = x[~pos]
    peak = neg[np.arange(len(neg)), neg[:, :, 7].argmax(1)]
    typical = np.concatenate((chosen, peak, neg[:, 5]))
    mu = typical.mean(0, dtype="d").astype("f")
    inv = (1 / np.maximum(typical.std(0, dtype="d"), 0.003)).astype("f")

    def prep(d):
        return torch.from_numpy(np.clip((d - mu) * inv, -5, 5))

    ref, impostors = prep(chosen), prep(neg)
    model = nn.Sequential(nn.Linear(WIDTH, 16), nn.Tanh(), nn.Linear(16, 1))
    optimizer = (ShiraStep if variant == "ss" else torch.optim.AdamW)(
        model.parameters(), lr=0.004, weight_decay=0.01
    )
    loss_log = []
    for step in range(640):
        a = ref[torch.randint(len(ref), (96,))]
        b = impostors[torch.randint(len(impostors), (112,))]
        positive = model(a)[:, 0]
        bsearch = model(b).squeeze(-1)
        # Penalize the largest false alarm over the *entire* search.
        negative = bsearch.amax(1)
        loss = (
            F.softplus(-positive).mean()
            + 1.85 * F.softplus(negative).mean()
            + 0.15 * F.softplus(bsearch).mean()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (0, 79, 159, 319, 639):
            loss_log.append(round(float(loss.item()), 5))
    w, b, v, o = (p.detach().numpy() for p in model.parameters())
    path = out / f"{variant}-{seed}.npz"
    params = {"center": mu, "inv": inv, "w": w, "b": b, "v": v[0], "offset": o[0]}
    np.savez(path, **params, cut=np.float32(0.5))
    score = Head(path).score(xv)
    cut = calibration(mv, score)
    if cut >= 1:
        raise ValueError("saturated controls")
    np.savez(path, **params, cut=cut)
    fp32 = Head(path)
    assert np.array_equal(fp32.score(xv), score)
    report = counts(mv, score, cut)
    return {
        "seed": seed,
        "variant": variant,
        "trace": loss_log,
        "cut": float(cut),
        "path": path.name,
        "sha": hashlib.sha256(path.read_bytes()).hexdigest(),
        **report,
    }


def run(root, out):
    train = read(root, "train")
    val = read(root, "val")
    out.mkdir(parents=True, exist_ok=True)
    variants = []
    for alg in ("adamw", "ss"):
        for seed in (789, 163, 207):
            report = fit(train, val, out, seed, alg)
            variants.append(report)
            print(
                report["path"],
                report["cut"],
                report["hits"],
                report["false"],
                report["before_event"],
                flush=True,
            )
    winner = max(variants, key=lambda r: r["hits"][0] - r["before_event"])
    result = {
        "train": audit(train),
        "val": audit(val),
        "baseline": reference(val),
        "models": variants,
        "winner": winner["path"],
    }
    print(result["winner"], result["baseline"]["joint"])
    Path("reports/known_audio_fit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    a = p.parse_args()
    run(a.root, a.root / "fit")
