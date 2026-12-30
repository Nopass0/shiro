"""Development-only selection of a three-member cooldown-aware jump ensemble."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench import motion_takeoff_fit as fit
from bench.motion_impulse_cache import cache

WEIGHTS = Path("models/motion/takeoff.bin")
REPORT = Path("reports/motion-takeoff-dev.json")
MAGIC = b"SHT1"
THRESHOLDS = tuple(i / 20 for i in range(2, 19))


def encode(models, cutoff):
    groups = [np.asarray([cutoff], dtype=">f4")]
    groups.extend(np.asarray(a, dtype=">f4") for model in models for a in model)
    return MAGIC + b"".join(v.tobytes() for v in groups)


def decode(raw):
    if raw[:4] != MAGIC:
        raise ValueError("Not a Takeoff checkpoint")
    flat = np.frombuffer(raw[4:], dtype=">f4").astype("f")
    if (
        not len(flat)
        or not 0 < flat[0] < 1
        or not np.isfinite(flat).all()
        or abs(flat).max() > 256
    ):
        raise ValueError("Invalid network")
    i, h = fit.INPUT, fit.HIDDEN
    values = []
    offset = 1
    for _ in fit.SEEDS:
        params = []
        for shape in [(i,), (i,), (h, i), (h,), (h,), (1,)]:
            end = offset + int(np.prod(shape))
            params.append(flat[offset:end].reshape(shape))
            offset = end
        if not ((params[1] > 0) & (params[1] <= 10.01)).all():
            raise ValueError("Invalid scale")
        values.append(params)
    if offset != len(flat):
        raise ValueError("Unexpected trailing bytes")
    return values, flat[0]


def probability(x, models):
    total = np.zeros(len(x), dtype="f")
    for mean, inv, w, b, h, c in models:
        latent = np.tanh(np.clip((x - mean) * inv, -5, 5) @ w.T + b)
        score = latent @ h + c + 2 * (x[:, -1] - 0.5)
        total += 1 / (1 + np.exp(-score))
    return total / len(models)


def domain(fresh, old, observed):
    # Re-admit only the original candidate if Fresh requested W *and* jump
    # and Impulse still proposes forward. Never synthesize a new source key.
    return (
        observed
        & (fresh[..., 0] > 0)
        & (fresh[..., 4] > 0)
        & (old[..., 0] > 0)
        & (old[..., 4] == 0)
    )


def apply(z, raw):
    models, cutoff = decode(raw)
    fresh, pulse, old, turn, observed, x = fit.context(z)
    editable = domain(fresh, old, observed)
    prob = probability(x[editable[observed]], models)
    result = old.copy()
    result[..., 4][editable] = prob >= cutoff
    return fresh, pulse, old, result, turn


def stats(jump, walk, turn, y, stable):
    request = np.broadcast_to(jump, (2, *jump.shape))
    ground = np.stack((np.ones_like(stable), stable))[:, :, None, :]
    key = fit.frozen.guard(request, ground)
    edge = fit.onset(key)
    gt = y[None, :, None, :, 4] > 0
    fw = y[None, :, None, :, 0] > 0
    side = fit.pulse.sign(y[None, :, None, :, -1])
    onset = fit.onset(gt)
    soon = fit.imminent(onset)
    triple = gt & fw & (side != 0)
    joint = key & walk & (turn != 0)
    idle = ~(gt | fw | (side != 0))

    def n(x):
        return x.sum((1, 3))

    def f1(pred, truth, hits):
        return 2 * n(hits) / np.maximum(1, n(pred) + n(truth))

    return np.stack(
        [
            f1(key, gt, key & gt),
            f1(joint, triple, joint & triple & (side == turn)),
            f1(edge, onset, edge & onset),
            f1(edge, onset, edge & soon),
            n(edge & soon),
            n(edge),
            n(key & idle),
        ],
        axis=-1,
    )


def eligible(gain):
    return bool(
        (gain[..., 6] <= 0).all()
        and (gain[..., 3] > 0).all()
        and (gain[0, :, 1] > 0).all()
        and (gain[0, :, 0] >= -0.005).all()
        and (gain[1, :, 1] >= -0.005).all()
        and (gain[..., 2] >= -0.005).all()
    )


def quality(d):
    """Balance strict press, joint action, exact onset, and causal 0..2 onset."""
    return float(
        np.mean(d[..., :4] * [0.6, 1.0, 0.5, 1.5]) * 4
        + 0.4 * (d[..., 3].min() + d[0, :, 1].min() + d[0, :, 0].min())
    )


def read(root, runs, variant, step):
    models = []
    for seed in fit.SEEDS:
        entry = next(
            v
            for v in runs
            if (v["seed"], v["model"], v["steps"]) == (seed, variant, step)
        )
        with np.load(root / f"{variant}-{seed}-{step}.npz", allow_pickle=False) as file:
            params = [file[k] for k in file.files]
        if entry["sha256"] != cache.sha(b"".join(v.tobytes() for v in params)):
            raise ValueError("Parameter integrity check")
        models.append(params)
    return models


def develop(cache_dir, root, weights, report):
    history = json.loads((root / "fit.json").read_bytes())
    z, y, stable = fit.baseline.series(cache_dir)
    z = z[:, 1:4]
    fresh, pulse, old, side, observe, x = fit.context(z)
    domain_mask = domain(fresh, old, observe)
    points = x[domain_mask[observe]]
    result = lambda m: stats(m[..., 4] > 0, m[..., 0] > 0, side, y, stable)
    ref = result(fresh)
    records = []
    experiments = []
    for model in range(len(fit.CONFIGS)):
        for step in fit.CHECKPOINTS:
            members = read(root, history["runs"], model, step)
            scores = probability(points, members)
            options = []
            for th in THRESHOLDS:
                curr = old.copy()
                curr[..., 4][domain_mask] = scores >= th
                value = result(curr)
                diff = value - ref
                options.append(
                    [
                        th,
                        eligible(diff),
                        round(quality(diff), 8),
                        int((scores >= th).sum()),
                    ]
                )
                if eligible(diff):
                    records.append((quality(diff), model, step, th, value))
            experiments.append({"model": model, "step": step, "candidates": options})
            print(model, step, sum(v[1] for v in options), flush=True)
    if not records:
        raise ValueError("No sufficient checkpoint on development")
    _, which, step, cutoff, value = max(records, key=lambda item: item[0])
    members = read(root, history["runs"], which, step)
    raw = encode(members, cutoff)
    _, _, _, selected, _ = apply(z, raw)
    if not np.array_equal(result(selected), value):
        raise ValueError("Checkpoint export mismatch")
    domain_count = domain_mask.sum((0, 2))
    changed = (selected[..., 4] != old[..., 4]).sum((0, 2))
    info = {
        "training": history,
        "input": {
            "episodes": cache.DEV,
            "frames": len(z) * fit.TICKS,
            "windows": len(z),
        },
        "data": {
            "pulse": cache.sha(fit.frozen.BASE),
            "impulse": cache.sha(fit.baseline.OUTPUT.read_bytes()),
        },
        "candidate_columns": [
            "threshold",
            "passes_dev",
            "quality",
            "restored_requests",
        ],
        "experiments": experiments,
        "selected": {
            "model": which,
            "step": step,
            "threshold": cutoff,
            "smallest_margin": round(
                float(np.min(abs(probability(points, members) - cutoff))), 7
            ),
        },
        "eligible": len(records),
        "columns": [
            "jump_f1",
            "joint_f1",
            "onset_f1",
            "lead_f1",
            "lead_tp",
            "starts",
            "idle_jump",
        ],
        "support": ["static", "stable"],
        "rates": fit.pulse.BASE,
        "eligible_requests": domain_count.tolist(),
        "restored_requests": changed.tolist(),
        "scores": {
            name: result(a).round(7).tolist()
            for name, a in (
                ("fresh", fresh),
                ("pulse", pulse),
                ("impulse", old),
                ("takeoff", selected),
            )
        },
        "bytes": len(raw),
        "sha256": cache.sha(raw),
    }
    print(info["selected"], info["eligible"], info["restored_requests"], flush=True)
    with weights.open("xb") as f:
        f.write(raw)
    with report.open("x") as f:
        json.dump(info, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("cache", "root", "weights", "report"):
        parser.add_argument(item, type=Path)
    a = parser.parse_args()
    develop(a.cache, a.root, a.weights, a.report)
