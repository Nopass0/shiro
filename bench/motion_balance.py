"""Research-only readout after the frozen RGB policy, for pre-recorded sessions."""

from __future__ import annotations

import numpy as np

from bench import motion_drift as drift
from bench import motion_veto

MAGIC = b"SBL1"
N, A, B, Y = motion_veto.N, 64, 40, 13
SHAPES = ((N,), (N,), (A, N), (A,), (B, A), (B,), (Y, B), (Y,))


def encode(weights):
    if tuple(v.shape for v in weights) != SHAPES:
        raise ValueError("Readout shape")
    return MAGIC + b"".join(np.asarray(v, dtype=">f4").tobytes() for v in weights)


def decode(data):
    if data[:4] != MAGIC:
        raise ValueError("Balance header")
    values = np.frombuffer(data[4:], dtype=">f4").astype("f")
    if not np.isfinite(values).all() or (abs(values) > 500).any():
        raise ValueError("Invalid weight")
    out = []
    pos = 0
    for shape in SHAPES:
        n = int(np.prod(shape))
        out.append(values[pos : pos + n].reshape(shape))
        pos += n
    if len(values) != pos or min(out[1]) <= 0:
        raise ValueError("Inconsistent size")
    return tuple(out)


def forward(x, w):
    m, r, a, b, c, d, e, f = w
    h = np.clip((x - m) * r, -6, 6)
    h = np.tanh(h @ a.T + b)
    h = np.tanh(h @ c.T + d)
    return h @ e.T + f


def features(z, cam):
    x, _ = motion_veto.inputs(z, cam)
    valid = z["age"] == 0
    valid[..., 0] = False
    return x, valid


def probability(x):
    key = 1 / (1 + np.exp(-np.clip(x[..., :7], -50, 50)))
    angles = x[..., 7:].reshape(*x.shape[:-1], 2, 3)
    probs = np.exp(angles - angles.max(-1, keepdims=True))
    return key, probs / probs.sum(-1, keepdims=True)


def read(z, w):
    cam = drift.correct(z, drift.decode(drift.WEIGHTS.read_bytes()))
    feat, valid = features(z, cam)
    s = np.zeros((*valid.shape, Y), dtype="f")
    s[valid] = forward(feat[valid], w)
    key, angle = probability(s)
    return key, angle, cam, valid


def cooldown(jump):
    # Recreate the original executor on constant support. Truth support is
    # not available at inference and must never enter this path.
    result = np.empty_like(jump)
    hold = np.zeros_like(jump[..., 0], dtype=bool)
    last = np.zeros_like(hold, dtype="i")
    for i in range(jump.shape[-1]):
        pressed = jump[..., i]
        start = pressed & ~hold & (i + 1 - last >= 9)
        hold = start | (hold & pressed)
        result[..., i] = hold
        last = np.where(start, i + 1, last)
    return result


def filter_jump(k):
    return (k & 111) | (cooldown((k & 16) > 0).astype("u1") << 4)


def decide(z, p, threshold=0.38, release=0.18, margin=0.0, parts=127, angle=0.1):
    key, rot, cam, valid = p
    old = z["fresh"]
    ready = valid & ((old != 0) | drift.sign(cam).any(-1))
    pending = np.zeros_like(key, dtype=bool)
    for t in range(key.shape[-2]):
        held = pending[..., t - 1, :] if t else False
        pending[..., t, :] = (
            key[..., t, :] >= np.where(held, release, threshold)
        ) & ready[..., t, None]
    if margin > 0:
        soft = np.abs(key - threshold) < margin
        pending = np.where(soft, (drift.bits(old) > 0) & ready[..., None], pending)
    encoded = pending.astype("u1") @ (1 << np.arange(7, dtype="u1"))
    trial = (old & (127 ^ parts)) | (encoded & parts)
    # At most one request per opposing axis; resolve using the same logits.
    for first, pair in [(0, 3), (2, 12)]:
        tied = (trial & pair) == pair
        take = np.where(key[..., first] >= key[..., first + 1], 1 << first, 2 << first)
        trial = np.where(tied, (trial & (127 ^ pair)) | take, trial).astype("u1")
    trial = np.where((trial & 65) == 1, trial, trial & 95).astype("u1")
    out = filter_jump(trial)
    if angle is None:
        turn = cam
    else:
        n = rot[..., 0] + rot[..., 2]
        sign = np.where(rot[..., 0] > rot[..., 2], -1.0, 1.0).astype("f")
        mark = (n >= angle) & ready[..., None]
        # At most one small correction. Never reverse an existing turn.
        small = (abs(cam) < 0.75) & (sign * cam > 0)
        turn = np.where(small & mark, sign * 0.751, cam)
    if (out[~valid] != 0).any() or (turn[~valid] != 0).any():
        raise ValueError("Stale signal")
    return out, turn


def rectify(z, key, *, jump=True, sprint=True):
    """Only refine airborne intent and sprint with eight consecutive pictures.

    Hysteresis applies to requests, before the executor's nine-tick guard.
    The horizontal axes, Shift and both camera axes are immutable. In
    particular there can be no new motion from rest.
    """
    if key.shape != (*z.shape, 7) or not np.isfinite(key).all():
        raise ValueError("Probability shape or value")
    if np.any((key < 0) | (key > 1)):
        raise ValueError("Expected probabilities")
    old = z["fresh"]
    fresh = (drift.fraction(z["age"]) == 1) & (np.arange(z.shape[-1]) >= 7)
    ready = fresh & ((old & 65) == 1)
    requested = old.copy()
    for bit, high, use in ((5, 0.62, sprint), (4, 0.38, jump)):
        if not use:
            continue
        mask = 1 << bit
        carry = (old[..., 0] & mask) != 0
        for t in range(1, z.shape[-1]):
            base = (old[..., t] & mask) != 0
            proposal = key[..., t, bit] >= np.where(carry, 0.1, high)
            carry = np.where(ready[..., t], proposal, base)
            requested[..., t] &= 127 ^ mask
            requested[..., t] |= carry.astype("u1") << bit
    out = filter_jump(requested)
    if (out[z["age"] != 0] != 0).any() or (out[old == 0] != 0).any():
        raise ValueError("New movement without fresh intent")
    return out
