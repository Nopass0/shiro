"""Conditional choice among subsets of an observed movement, never extra controls.

The current combination determines a small feasible set. Its two optional
components are a lateral key and sprint. Other keys and both camera axes stay
immutable. Released keys cannot create additional key press edges, even in
uncertain sequences: once allowed, a key stays on until its own proposal ends.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bench import motion_drift as drift

SOURCE = Path("models/motion/drift.bin")
N = 91 + 2 + 7 * 3 + 2
H = 24
STATES = 4
FORMAT = b"SVT1"
LAYOUT = ((N,), (N,), (H, N), (H,), (STATES, H), (STATES,))
MODE = {0: "keep", 1: "no_strafe", 2: "no_sprint", 3: "neither"}


def decode(blob: bytes):
    if blob[:4] != FORMAT:
        raise ValueError("Expected SVT1")
    weights = np.frombuffer(blob[4:], dtype=">f4").astype("f")
    if not np.isfinite(weights).all() or (abs(weights) > 1e4).any():
        raise ValueError("Nonfinite or extreme weights")
    values = []
    pos = 0
    for shape in LAYOUT:
        n = int(np.prod(shape))
        values.append(weights[pos : pos + n].reshape(shape))
        pos += n
    if len(weights) != pos:
        raise ValueError("Wrong size")
    return tuple(values)


def encode(values):
    if tuple(v.shape for v in values) != LAYOUT:
        raise ValueError("Wrong layer shape")
    return FORMAT + b"".join(np.asarray(v, dtype=">f4").tobytes() for v in values)


def inputs(z, angle):
    """Pre-cooldown observations. Excludes truth and future inputs."""
    x, valid = drift.features(z)
    key = z["fresh"]
    dense = drift.fraction(z["age"])
    held = drift.bits(key)
    scores = z["raw"][..., :7].astype("f")
    last, memory, rate = (np.zeros_like(held) for _ in range(3))
    for i in range(1, key.shape[-1]):
        new = z["age"][..., i - 1, None] == 0
        prev = held[..., i - 1, :]
        last[..., i, :] = prev
        memory[..., i, :] = memory[..., i - 1, :] + np.where(
            new, 0.20 * (scores[..., i - 1, :] - memory[..., i - 1, :]), 0
        )
        rate[..., i, :] = rate[..., i - 1, :] + np.where(
            new, 0.20 * (prev - rate[..., i - 1, :]), 0
        )
    u = np.concatenate(
        [x, angle, last, memory, rate, dense[..., None], (angle[..., 1:] ** 2)], -1
    )
    mask = valid & ((key & (12 | 32)) != 0)
    if u.shape[-1] != N:
        raise ValueError("Unexpected input")
    return u, mask


def outputs(features, weights):
    mean, inv, w0, b0, w1, b1 = weights
    h = np.tanh(np.clip((features - mean) * inv, -6, 6) @ w0.T + b0)
    return h @ w1.T + b1


def likelihood(logits):
    u = np.exp(np.clip(logits - logits.max(-1, keepdims=True), -60, 0))
    return u / u.sum(-1, keepdims=True)


def feasible(keys):
    """A side request is exclusive. Sprint need not be active to remove a side."""
    can_side = (keys & 12) != 0
    can_sprint = (keys & 32) != 0
    return np.stack(
        [np.ones_like(can_side), can_side, can_sprint, can_side & can_sprint], -1
    )


def choose(key, logits, cutoff, locking=True):
    """Keep the exact action unless its alternative has enough extra support."""
    options = feasible(key)
    probs = likelihood(np.where(options, logits, -1e4))
    winner = np.argmax(probs, -1)
    gain = probs.max(-1) - probs[..., 0]
    drop = np.where(gain > cutoff, winner, 0)
    clear = (((drop & 1) > 0) * 12 + ((drop & 2) > 0) * 32).astype("u1")
    chosen = (key & ~clear).copy()
    if locking:
        for t in range(1, key.shape[-1]):
            chosen[..., t] |= chosen[..., t - 1] & key[..., t] & 44
    return chosen


def validate(previous, chosen):
    if (
        chosen.dtype != np.uint8
        or previous.dtype != np.uint8
        or chosen.shape != previous.shape
    ):
        raise ValueError("Keys must align")
    if (chosen & ~previous).any() or ((chosen ^ previous) & 211).any():
        raise ValueError("Expanded permissions")
    if (chosen[..., :-1] & previous[..., 1:] & ~chosen[..., 1:]).any():
        raise ValueError("Released a continuing accepted key")
    if (
        ((chosen & 12) == 12).any()
        or ((chosen & 3) == 3).any()
        or ((chosen & 96) == 96).any()
    ):
        raise ValueError("Incompatible requests")


def predict(z, angle, weights, cutoff):
    x, mask = inputs(z, angle)
    logits = np.zeros((*mask.shape, STATES), "f")
    logits[mask] = outputs(x[mask], weights)
    keys = z["fresh"]
    chosen = choose(keys, logits, cutoff)
    validate(keys, chosen)
    return chosen
