"""Development-only configuration sweep and self-contained weights for Impulse."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from bench import motion_impulse_fit as fit
from bench import motion_pulse_fit as pulse
from bench.motion_impulse_cache import cache, load

OUTPUT = Path("models/motion/impulse.bin")
DEVELOPMENT = Path("reports/motion-impulse-dev.json")


def encode(values, cfg):
    return fit.HEADER + b"".join(
        np.asarray(a, dtype=">f4").tobytes() for a in [*values, cfg]
    )


def decode(raw):
    if raw[:4] != fit.HEADER:
        raise ValueError("Wrong Impulse header")
    flat = np.frombuffer(raw[4:], dtype=">f4").astype("f")
    i, h, o = fit.INPUT, fit.HIDDEN, fit.OUTPUT
    values, offset = [], 0
    for size in [(i,), (i,), (h, i), (h,), (o, h), (o,), (4,)]:
        end = offset + int(np.prod(size))
        values.append(flat[offset:end].reshape(size))
        offset = end
    if (
        offset != len(flat)
        or not np.isfinite(flat).all()
        or abs(flat).max() > 256
        or (values[1] <= 0).any()
        or (values[1] > 10.01).any()
        or not ((0 <= values[-1]) & (values[-1] <= 1)).all()
    ):
        raise ValueError("Bad Impulse parameters")
    return values[:-1], values[-1]


def accept(output, fraction, cfg):
    joint, idle, threshold, discount = np.asarray(cfg, dtype="f")
    priority = output[:, 4] + joint * output[:, 1] - idle * output[:, 3]
    return priority >= threshold * np.where(
        fraction <= 0.36, 1 - discount, np.float32(1)
    )


def apply(z, model):
    values, costs = decode(model)
    basic, turn, previous, eligible, x = fit.context(z)
    use = accept(fit.predict(x, values), x[:, pulse.IN - 1], costs)
    proposed = previous.copy()
    proposed[..., 4][eligible] *= use
    return basic, previous, proposed, turn


def diagnostics(jump, walk, turn, y, stable):
    ground = np.stack((np.ones_like(stable), stable))[:, :, None, :]
    request = np.broadcast_to(jump, (2, *jump.shape))
    step = fit.guard(request, ground)
    true_jump = y[None, :, None, :, 4] > 0
    true_walk = y[None, :, None, :, 0] > 0
    true_turn = pulse.sign(y[None, :, None, :, -1])
    idle = ~(true_jump | true_walk | (true_turn != 0))
    pred = step & walk & (turn != 0)
    true = true_jump & true_walk & (true_turn != 0)
    count = lambda a: a.sum(axis=(1, 3))
    return np.stack(
        [
            2 * count(step & true_jump) / np.maximum(1, count(step) + count(true_jump)),
            2
            * count(pred & true & (turn == true_turn))
            / np.maximum(1, count(pred) + count(true)),
            count(step & idle),
        ],
        axis=-1,
    )


def series(root):
    rows = [load(root, r) for r in cache.known("dev")]
    z = np.concatenate([a for a, _, _ in rows], dtype=cache.DTYPE)
    y = np.concatenate([b for _, b, _ in rows])
    g = np.concatenate([c for _, _, c in rows])
    return z, y, g


def grid():
    yield from itertools.product(
        (0.0, 0.25, 0.5, 1.0),
        (0.0, 0.25, 0.5),
        (i / 100 for i in range(8, 33, 2)),
        (0.0, 0.5),
    )


def select(samples, y, stable, model):
    raw, turn, before, mask, inp = samples
    walk, jump = before[..., 0] > 0, before[..., 4] > 0
    reference = diagnostics(raw[..., 4] > 0, raw[..., 0] > 0, turn, y, stable)
    output = fit.predict(inp, model)
    candidates = []
    checked = set()
    for cfg in grid():
        use = accept(output, inp[:, pulse.IN - 1], cfg)
        key = np.packbits(use & jump[mask]).tobytes()
        if key in checked:
            continue
        checked.add(key)
        new = jump.copy()
        new[mask] &= use
        result = diagnostics(new, walk, turn, y, stable)
        delta = result - reference
        # This is calibration. No held recording may participate in this search.
        if (
            (delta[0, :, 1] <= 0).any()
            or (delta[0, :, 0] < 0).any()
            or (delta[1, :, 1] < -0.0015).any()
            or (delta[:, :, 2] > 0).any()
        ):
            continue
        band = min(delta[0, :, 1].min(), 0.005)
        quality = (result[0, :, 1] + 0.45 * result[0, :, 0]).mean() + 0.8 * band
        quality += 0.45 * min(delta[1, :, 1].min(), 0)
        candidates.append((float(quality), cfg, result))
    return len(checked), candidates


def develop(root, fits, output, report):
    z, y, stable = series(root)
    history = json.loads((fits / "fit.json").read_bytes())
    samples = fit.context(z[:, 1:4])
    raw, turn, before, mask, _ = samples
    records = []
    for index, run in enumerate(history["runs"]):
        with np.load(fits / f"trial-{index}.npz", allow_pickle=False) as f:
            arrays = [f[k] for k in f.files]
        if cache.sha(b"".join(a.tobytes() for a in arrays)) != run["sha256"]:
            raise ValueError("Wrong checkpoint")
        tested, valid = select(samples, y, stable, arrays)
        print(index, tested, len(valid), flush=True)
        run.update(distinct=tested, eligible=len(valid))
        if valid:
            quality, chosen, result = max(valid, key=lambda row: row[0])
            run.update(best_quality=round(quality, 8), best=chosen)
            records.append((quality, index, chosen, arrays, result))
    if not records:
        raise RuntimeError("No acceptable development checkpoint")
    _, best, cfg, values, selected = max(records, key=lambda row: row[0])
    model = encode(values, cfg)
    a, b, c, h = apply(z[:, 1:4], model)

    def summarize(v):
        return diagnostics(v[..., 4] > 0, v[..., 0] > 0, h, y, stable).round(7).tolist()

    if (
        not np.array_equal(a, raw)
        or not np.array_equal(b, before)
        or not np.array_equal(h, turn)
        or summarize(c) != selected.round(7).tolist()
    ):
        raise ValueError("Float export changed behaviour")
    item = {
        "training": history,
        "development": {
            "episodes": list(cache.DEV),
            "windows": len(z),
            "ticks": len(z) * fit.N,
        },
        "domain": int(mask.sum()),
        "pulse": cache.sha(fit.BASE),
        "sha256": cache.sha(model),
        "selected": best,
        "config": cfg,
        "bytes": len(model),
        "columns": ["jump_f1", "joint_f1", "idle_jump"],
        "support": ["always", "stable_height"],
        "rates": list(pulse.BASE),
        "measurements": {
            "fresh": summarize(a),
            "pulse": summarize(b),
            "impulse": summarize(c),
        },
    }
    print(best, cfg, item["sha256"], flush=True)
    with output.open("xb") as f:
        f.write(model)
    with report.open("x") as f:
        json.dump(item, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "fits", "output", "report"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    develop(a.cache, a.fits, a.output, a.report)
