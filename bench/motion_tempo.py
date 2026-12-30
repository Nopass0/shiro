"""Predict a later sprint fraction from one lesson of seven movement keys."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bench import motion_imprint as im
from bench import motion_rhythm as rhythm
from bench import motion_tempo_keys as source

WEIGHTS = Path("models/motion/tempo.bin")
DEV = Path("reports/motion-tempo-dev.json")
DIM = 24
HIDDEN = 8
SIZE = 4 + 4 * (2 * DIM + (DIM + 1) * HIDDEN + (HIDDEN + 1))
MINIMUM = 20


def targets(keys):
    run, walk = rhythm.count(keys)
    return run / np.maximum(1, walk), walk


def features(k):
    if k.ndim != 2 or k.shape[1] != source.S or k.dtype != np.uint8 or (k > 127).any():
        raise ValueError("A lesson must contain exactly 160 ticks")
    forward = (k & 1) > 0
    run = (k & 33) == 33
    n = forward.sum(1)
    r = run.sum(1)
    out = [n / 160, r / 160, r / np.maximum(1, n)]
    for first in range(0, 160, 40):
        f = forward[:, first : first + 40].sum(1)
        s = run[:, first : first + 40].sum(1)
        out.extend((f / 40, s / 40, s / np.maximum(1, f)))
    recent = forward[:, -20:].sum(1)
    index = np.max(np.arange(160)[None, :] * forward, axis=1)
    last = np.take_along_axis(run, index[:, None], axis=1)[:, 0]
    out.extend(
        (
            (forward & ~im.prior(forward)).sum(1) / 10,
            (run & ~im.prior(run)).sum(1) / 10,
            np.sum((k & 16) > 0, axis=1) / 160,
            np.sum((k & 12) > 0, axis=1) / 160,
            recent / 20,
            run[:, -20:].sum(1) / np.maximum(1, recent),
            forward[:, -1],
            last,
            (159 - index) / 160,
        )
    )
    return np.column_stack(out).astype("f")


def read(blob):
    if not blob.startswith(b"TPM2") or len(blob) != SIZE:
        raise ValueError("Tempo format")
    flat = np.frombuffer(blob[4:], "<f4")
    if not np.isfinite(flat).all():
        raise ValueError("Tempo weights")
    start = 0
    parts = []
    for shape in ((DIM,), (DIM,), (HIDDEN, DIM), (HIDDEN,), (1, HIDDEN), (1,)):
        end = start + int(np.prod(shape))
        parts.append(flat[start:end].reshape(shape))
        start = end
    if not (parts[1] > 0).all():
        raise ValueError("Feature scale")
    return tuple(parts)


def predict(keys, blob):
    mean, scale, w, b, v, a = read(blob)
    x = np.clip((features(keys) - mean) * scale, -5, 5)
    logits = np.tanh(x @ w.T + b) @ v.T + a
    return np.clip(features(keys)[:, 2] + 0.25 * logits[:, 0], 0, 1).astype(float)


def forecast(support, prior, blob, smoothing, linear):
    x = features(support)
    ratio, n = targets(support)
    index = np.arange(len(support))
    last = np.max(np.arange(160)[None, :] * (support & 1 > 0), axis=1)
    final_state = (support[:, -1] & 32) > 0
    recent, m = targets(support[:, -20:])

    def smooth(pseudo):
        return (ratio * n + prior * pseudo) / (n + pseudo)

    raw = np.where(n == 0, prior, ratio)
    linear = np.asarray(linear)
    return {
        "training_prior": np.full(len(n), prior),
        "last_state": final_state.astype(float),
        "last_forward": np.where(n == 0, prior, support[index, last] & 32 > 0),
        "recent": np.where(m == 0, raw, recent),
        "fraction": raw,
        "smoothed": smooth(20),
        "tuned": smooth(smoothing),
        "linear": np.clip(x @ linear[1:] + linear[0], 0, 1),
        "network": predict(support, blob),
    }


def scores(estimates, query):
    r, n = rhythm.count(query)
    out = {}
    for name, p in estimates.items():
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) or p.shape != r.shape:
            raise ValueError("Rate prediction")
        d = rhythm.comparison(p, query)
        out[name] = {k: round(float(v.sum() / n.sum()), 7) for k, v in d.items()}
        out[name]["mean"] = round(float((p * n).sum() / n.sum()), 7)
    return out


def evaluate(data, blob, coefficients):
    z, ident = data
    support, query = z[:, 0], z[:, 1]
    pred = forecast(
        support,
        coefficients["prior"],
        blob,
        coefficients["smoothing"],
        coefficients["linear"],
    )
    active = rhythm.count(support)[1] >= MINIMUM
    _, later = rhythm.count(query)
    labels = np.unique(ident[active], return_inverse=True)[1]
    subset = {k: v[active] for k, v in pred.items()}
    subset["crossed"] = subset["network"][im.different(labels)]
    future = query[active]
    run, walk = rhythm.count(future)
    network = rhythm.comparison(subset["network"], future)
    intervals = {
        n: {
            k: rhythm.interval(labels, walk, v - network[k])
            for k, v in rhythm.comparison(p, future).items()
        }
        for n, p in subset.items()
        if n != "network"
    }
    return {
        "recordings": len(np.unique(ident)),
        "eligible_recordings": len(np.unique(labels)),
        "pairs": len(support),
        "eligible": int(active.sum()),
        "scored": int((walk > 0).sum()),
        "forward": int(walk.sum()),
        "forward_all": int(later.sum()),
        "sprint": int(run.sum()),
        "eligible_rate": round(float(run.sum() / walk.sum()), 7),
        "eligible_scores": scores(subset, future),
        "improvement_intervals": intervals,
        "first_4s": scores(subset, future[:, :80]),
        "last_4s": scores(subset, future[:, 80:]),
        "unfiltered": scores(pred, query),
    }
