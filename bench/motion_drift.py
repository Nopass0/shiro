"""Bounded RGB camera correction. The inference functions take no labels.

JVM replays include all 160 physics ticks, with zeros on dropped observations.
Labels are used solely for scoring, training and in the optional seven-button
demonstration in a separate, earlier interval.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bench.motion_pulse_cache import TICKS

WEIGHTS = Path("models/motion/drift.bin")
DEV = Path("reports/motion-drift-dev.json")
FREEZE = Path("reports/motion-drift-freeze.json")
HELD = Path("reports/motion-drift-held.json")
HEADER = b"SHD1"
INPUTS, HIDDEN, OUTPUTS = 91, 40, 4
LAYOUT = (
    (INPUTS,),
    (INPUTS,),
    (HIDDEN, INPUTS),
    (HIDDEN,),
    (OUTPUTS, HIDDEN),
    (OUTPUTS,),
)
CUT = np.asarray(
    [[0.25 * g ** (-0.34), 0.5 * g ** (-0.34)] for g in range(1, 5)], dtype="f"
)
METHODS = ("fresh", "slower", "drift")


def encode(values):
    raw = HEADER + b"".join(np.asarray(v, dtype=">f4").tobytes() for v in values)
    decode(raw)
    return raw


def decode(raw):
    if raw[:4] != HEADER:
        raise ValueError("Drift version")
    values = np.frombuffer(raw[4:], ">f4").astype("f")
    if not np.isfinite(values).all() or (np.abs(values) > 256).any():
        raise ValueError("Invalid Drift parameter")
    offset = 0
    weights = []
    for shape in LAYOUT:
        end = offset + int(np.prod(shape))
        weights.append(values[offset:end].reshape(shape))
        offset = end
    if offset != len(values) or min(weights[1]) <= 0 or max(weights[1]) > 10.01:
        raise ValueError("Drift size or scale")
    return weights


def bits(k):
    return ((k[..., None] >> np.arange(7)) & 1).astype("f")


def sign(c):
    return np.sign(c) * (np.abs(c) >= 0.75)


def gap(age):
    """Index by time since previous accepted frame, in client ticks."""
    g = np.zeros(age.shape, dtype="f")
    g[..., 1:] = np.clip(age[..., :-1].astype(int) + 1, 1, 4)
    return g


def features(z):
    """The only carried state is two 16-component vectors and the gap."""
    age = z["age"]
    f = z["raw"].astype("f")
    c = z["camera"].astype("f")
    motion = f[..., 29:]
    now = np.concatenate([c, abs(c), sign(c), motion, abs(motion[..., :4])], -1)
    last = np.zeros_like(now)
    ema = np.zeros_like(now)
    for t in range(1, age.shape[-1]):
        seen = age[..., t - 1, None] == 0
        prev = now[..., t - 1, :]
        last[..., t, :] = np.where(seen, prev, last[..., t - 1, :])
        old = ema[..., t - 1, :]
        ema[..., t, :] = np.where(seen, 0.30 * prev + 0.70 * old, old)
    dt = gap(age)
    x = np.concatenate(
        [
            f[..., :29],
            bits(z["fresh"]),
            now,
            last,
            ema,
            np.sign(c) * last[..., :2],
            np.sign(c) * ema[..., :2],
            abs(c - last[..., :2]),
            dt[..., None],
        ],
        -1,
    )
    return x, (age == 0) & (dt > 0)


def project(c, scores, threshold, *, soften=False):
    """Shrink each axis. Keep yaw class; pitch may also be muted."""
    a = np.abs(c)
    on = a >= 0.75

    keep = scores[..., 2] >= threshold * scores[..., 3]
    low = np.minimum(a, 0.751 * on)
    u = low + (a - low) * scores[..., :2]
    neutral = np.minimum(0.72, a[..., 0] * scores[..., 0] * 0.55) if soften else 0
    u[..., 0] = np.where(on[..., 0] & ~keep, neutral, u[..., 0])
    return np.sign(c) * np.minimum(u, a)


def fraction(age):
    """Fraction of current and previous seven ticks with an accepted image."""
    count = np.cumsum(age == 0, axis=-1)
    count[..., 8:] -= count[..., :-8].copy()
    span = np.minimum(8, 1 + np.arange(age.shape[-1]))
    return count.astype("f") / span.astype("f")


def correct(z, values, *, soften=False, calibration=1):
    c = z["camera"].astype("f")
    x, valid = features(z)
    mean, inv, w0, b0, w1, b1 = values
    h = np.tanh(np.clip((x[valid] - mean) * inv, -6, 6) @ w0.T + b0)
    scores = 1 / (1 + np.exp(-np.clip(h @ w1.T + b1, -70, 70)))
    quiet = (z["fresh"][valid] == 0) & (abs(c[valid, 1]) < 0.75)
    if calibration == 0:
        # Frozen pilot decoder used while selecting the multi-horizon objective.
        threshold = CUT[x[valid, -1].astype(int) - 1, (~quiet).astype(int)]
    elif calibration == 1:
        threshold = fraction(z["age"])[valid] * np.where(quiet, 0.25, 0.5).astype("f")
    else:
        raise ValueError("Unknown Drift calibration")
    c[valid] = project(c[valid], scores, threshold, soften=soften)
    return c


def slower(c, age):
    """Dev-tuned slowdown comparator, also bound by the yaw class."""
    g = np.maximum(1, gap(age))
    u = np.abs(c) * np.array([0.50, 0.80], dtype="f") / g[..., None]
    u[..., 1] = np.maximum(u[..., 1], 0.751 * (abs(c[..., 1]) >= 0.75))
    return np.sign(c) * np.minimum(abs(c), u)


def validate(before, after):
    if (
        after.shape != before.shape
        or not np.isfinite(after).all()
        or (abs(after) > abs(before)).any()
        or (after * before < 0).any()
        or not np.array_equal(sign(before[..., 1]), sign(after[..., 1]))
    ):
        raise ValueError("New, reversed or enlarged action")


# Store additive data per window first. Confidence intervals must resample
# whole episodes, never the nearby windows or individual frames.
FIELDS = (
    "ticks",
    "exact",
    "active",
    "active_exact",
    "idle_false",
    "buttons_exact",
    "pitch",
    "pitch_match",
    "pitch_guess",
    "pitch_true",
    "yaw_match",
    "yaw_guess",
    "yaw_true",
    "forward_turn_match",
    "forward_turn_guess",
    "forward_turn_true",
    "triple_match",
    "triple_guess",
    "triple_true",
    "mae_pitch",
    "mae_yaw",
    "turning_pitch",
    "turning_yaw",
    "true_pitch_mass",
    "true_yaw_mass",
    "both_match",
    "both_guess",
    "both_true",
)
DRIFT = tuple(f"drift_{h}_{axis}" for h in (10, 40, 160) for axis in ("pitch", "yaw"))


def counts(y, k, c, focus=None):
    if (
        k.ndim != 2
        or y.shape != (*k.shape, 11)
        or c.shape != (*k.shape, 2)
        or k.shape[-1] != TICKS
    ):
        raise ValueError("Expected aligned 8 s windows")
    use = np.ones_like(k, bool) if focus is None else focus
    if use.shape != k.shape or use.dtype != bool:
        raise ValueError("Invalid observation mask")
    kb = bits(k)
    truth = y[..., :7]
    human = y[..., -2:].astype("d")
    d = c - human
    pred, answer = sign(c), sign(human)
    active = truth.any(-1) | answer.any(-1)
    emitted = kb.any(-1) | pred.any(-1)
    buttons = (kb == truth).all(-1)
    exact = buttons & (pred == answer).all(-1)
    p, q = pred[..., 0], answer[..., 0]
    values = [use, exact, active, exact & active, ~active & emitted, buttons, p == q]
    values.extend([(p == q) & (p != 0), p != 0, q != 0])
    for count in (0, 1, 2):
        out = pred[..., 1] != 0
        gt = answer[..., 1] != 0
        for j in (0, 4)[:count]:
            out &= kb[..., j] > 0
            gt &= truth[..., j] > 0
        values.extend([out & gt & (pred[..., 1] == answer[..., 1]), out, gt])
    values.extend([np.abs(d[..., i]) for i in (0, 1)])
    values.extend([np.abs(c[..., i]) for i in (0, 1)])
    values.extend([np.abs(human[..., i]) for i in (0, 1)])
    both = kb.any(-1) & pred.any(-1)
    two = truth.any(-1) & answer.any(-1)
    values.extend([exact & both & two, both, two])
    total = np.stack([(v * use).sum(-1, dtype="d") for v in values], -1)
    if total.shape[-1] != len(FIELDS):
        raise ValueError("Statistic layout")
    if focus is None:
        # Sum signed angular errors over complete non-overlapping spans. Never
        # delete a stale tick or join consecutive trials for a path metric.
        drift = [
            np.abs(d.reshape(len(d), -1, h, 2).sum(2)).mean(1) for h in (10, 40, 160)
        ]
        total = np.concatenate([total, *drift], -1)
    return total


def scores(n):
    """Pooled statistics for either one sum or a matrix of bootstrap sums."""
    agg = dict(zip(FIELDS, np.moveaxis(n, -1, 0)))
    denom = np.maximum(agg["ticks"], 1)
    out = {
        key: agg[key] / denom
        for key in ("exact", "buttons_exact", "pitch", "mae_pitch", "mae_yaw")
    }
    out["active_exact"] = agg["active_exact"] / np.maximum(1, agg["active"])
    out["idle_false"] = agg["idle_false"] / np.maximum(1, agg["ticks"] - agg["active"])
    for key in ("pitch", "yaw", "forward_turn", "triple", "both"):
        out[key + "_f1"] = (
            2
            * agg[key + "_match"]
            / np.maximum(1, agg[key + "_true"] + agg[key + "_guess"])
        )
    for name in ("pitch", "yaw"):
        out["travel_" + name] = agg["turning_" + name] / np.maximum(
            1, agg["true_" + name + "_mass"]
        )
    if n.shape[-1] == len(FIELDS) + len(DRIFT):
        for i, key in enumerate(DRIFT):
            out[key] = n[..., len(FIELDS) + i] * TICKS / denom
    return out


def summary(count):
    n = count.sum(0)
    a = dict(zip(FIELDS, n))
    report = {
        k: int(a[k])
        for k in (
            "ticks",
            "active",
            "exact",
            "active_exact",
            "idle_false",
            "pitch_match",
            "pitch_guess",
            "pitch_true",
            "triple_match",
            "triple_guess",
            "triple_true",
        )
    }
    return {
        "counts": report,
        "scores": {k: round(float(v), 7) for k, v in scores(n).items()},
    }
