"""Fit a ridge prior and an 8x8 residual covariance for in-session retries."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

FEATURES, ARMS = 104, 8
COUNT = {"train": 316, "dev": 28}
ROWS = {"train": 2200, "dev": 160}
MAGIC = b"PRL1"
ALPHA = 0.2
NOISE = 0.02


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(raw: bytes, part):
    shape = (COUNT[part], FEATURES + ARMS)
    if len(raw) != np.prod(shape) * 4:
        raise ValueError("Incomplete trajectory subset")
    m = np.frombuffer(raw, dtype="<f4").reshape(*shape).astype(np.float64)
    if not np.isfinite(m).all() or (np.abs(m) > 40).any():
        raise ValueError("Trace outside supported range")
    x, y = m[:, :FEATURES], m[:, FEATURES:]
    if not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("Terminal feedback must be binary")
    return x, y


def fit(x, y):
    mean = x.mean(0)
    offset = y.mean(0)
    centred = x - mean
    gram = centred.T @ centred
    penalty = ALPHA * gram.trace() / len(x)
    weights = np.linalg.solve(
        gram + penalty * np.eye(FEATURES), centred.T @ (y - offset)
    )
    residual = y - offset - centred @ weights
    m = np.vstack([weights, offset - mean @ weights])
    v = np.cov(residual.T)
    if np.linalg.eigvalsh(v).min() < 1e-6:
        raise ValueError("Degenerate residual covariance")
    return m.astype(np.float32), v.astype(np.float32)


def predict(x, weights):
    # Exact left-to-right single-precision multiply, then add, as in Rust.
    delta = x.astype(np.float32)[:, :, None] * weights[None, :-1, :]
    q = np.broadcast_to(weights[-1], (len(x), ARMS)).copy()
    for j in range(FEATURES):
        q += delta[:, j]
    return q


def prior_bytes(weights, covariance):
    return (
        MAGIC + weights.T.astype("<f4").tobytes() + covariance.astype("<f4").tobytes()
    )


def frozen_order(y):
    failed = y.copy()
    order = []
    while len(order) < ARMS:
        counts = failed.sum(0)
        counts[order] = -1.0
        k = int(counts.argmax())
        failed = failed[failed[:, k] == 0]
        order.append(k)
    return order


def adaptive(q, initial):
    m = q.copy()
    v = initial.copy()
    order = []
    for _ in range(ARMS):
        candidates = m.copy()
        candidates[order] = -np.inf
        k = int(candidates.argmax())
        order.append(k)
        # This branch is only reached after all earlier choices failed.
        gain = v[k] / (v[k, k] + np.float32(NOISE))
        v -= gain[:, None] * v[k : k + 1, :]
        m -= gain * m[k]
    return order


def coverage(y, order):
    outcomes = np.take_along_axis(y, order, axis=1)
    return np.maximum.accumulate(outcomes, axis=1).sum(0).astype(int).tolist()


def report(x, y, fixed, params):
    w, cov = params
    q = predict(x, w)
    return {
        "failed": len(y),
        "per_arm": y.sum(0).astype(int).tolist(),
        "fixed": coverage(y, np.broadcast_to(fixed, y.shape)),
        "frozen": coverage(y, np.argsort(-q, axis=1, kind="stable")),
        "updates": coverage(y, np.stack([adaptive(m, cov) for m in q])),
        "residual_mse": float(((q - y) ** 2).mean()),
    }


def run(train, dev, out):
    a, b = train.read_bytes(), dev.read_bytes()
    x, y = load(a, "train")
    v, z = load(b, "dev")
    params = fit(x, y)
    fixed = frozen_order(y)
    model = prior_bytes(*params)
    with out.open("xb") as f:
        f.write(model)
    return {
        "inputs": FEATURES,
        "arms": ARMS,
        "alpha": ALPHA,
        "noise": NOISE,
        "initial_starts": ROWS,
        "interrupted_training": [{"seed": 4563933, "arm": 4, "stop": 133}],
        "order_0_based": fixed,
        "train_sha256": digest(a),
        "dev_sha256": digest(b),
        "model_sha256": digest(model),
        "bytes": len(model),
        "training_in_sample": report(x, y, fixed, params),
        "development": report(v, z, fixed, params),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "dev", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), indent=2))
