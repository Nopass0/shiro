"""Marked joy and anger on the cl15 text-to-speech path.

The two local F0/energy predictors are learned from the speaker's existing
joy and annoyance shards. The stronger theatrical delivery is an extrapolation,
not a recorded emotional state. Fitting is reproduced by bench.voice_emphasis.
"""

from __future__ import annotations

import re

import numpy as np

from .mel import delivery_code
from .mel_dialogue import SIZE, harmonics
from .mel_expression import progress

SOURCE = "44069a7bec1383d13f0e3549b41d104f5b9a0f48f3d1a4f0a5e70b922e5196a5"
MODES = {"elated": "joy", "angry": "annoyed"}

# 17 features × (pitch, strength), joy first. Keep small enough to ship
# with the reader. These rounded coefficients contain no reference audio.

WEIGHTS = np.array(
    [
        [
            [0.30224, 0.55397],
            [1.00948, 0.83414],
            [1.3021, 0.82715],
            [1.15015, 0.89354],
            [1.18593, 0.90274],
            [0.11248, 0.93434],
            [-0.79792, 0.48375],
            [-0.10475, 0.02743],
            [-0.04768, 0.07838],
            [-0.03746, -0.02635],
            [0.00873, 0.03149],
            [-0.20402, -0.03513],
            [0.52601, 0.22692],
            [-0.17087, -0.09305],
            [-0.32597, -0.15239],
            [-0.09359, 0.16905],
            [-0.21445, -0.22071],
        ],
        [
            [-0.55125, 0.87099],
            [-0.25302, 1.07922],
            [0.06811, 1.13322],
            [-0.1049, 1.13198],
            [-0.19953, 1.17814],
            [-0.65517, 1.00799],
            [-1.41647, 0.2485],
            [-0.13657, 0.04743],
            [-0.29589, -0.00764],
            [0.29959, 0.04356],
            [-0.26388, -0.07757],
            [0.12843, 0.05452],
            [0.09971, 0.16914],
            [-0.63961, -0.2607],
            [-0.46956, -0.02999],
            [-0.17636, -0.07686],
            [0.04763, 0.09103],
        ],
    ],
    dtype="f",
)


def automatic_mode(mode, expression):
    """Choose once per utterance. A guarded response never escalates itself."""
    if mode != "auto":
        return mode if mode in MODES else None
    if not isinstance(expression, dict) or expression.get("nuance", True) is not True:
        return None
    strength = expression.get("strength")
    tone = expression.get("tone")
    if not all(type(x) in (int, float) for x in (strength, tone)):
        return None
    if not 0.77 <= strength <= 1 or not -1 <= tone <= 1:
        return None
    delivery = expression.get("delivery")
    intent = expression.get("intent")
    if (
        delivery in ("bright", "playful", "joy")
        and intent in ("ликуя", "в восторге")
        and tone >= 0.50
    ):
        return "elated"
    if (
        delivery in ("annoyed", "serious")
        and intent in ("сердито", "гневно")
        and tone <= -0.5
    ):
        return "angry"
    return None


def basis(phase, distance):
    """Triangular phrase windows and stress-relative windows on the mel clock."""
    scale = np.abs(phase[:, None] * 6 - np.arange(7)[None])
    offset = (distance[:, None] - np.array([-12, -5, 2, 9, 16])[None]) / 5
    stress = np.exp(-0.5 * offset**2)
    return np.column_stack(
        (np.maximum(0, 1 - scale), stress, stress * (phase[:, None] * 2 - 1))
    )


def nearest(hints, spans, count):
    """Signed time from the closest emphasized vowel in 256-sample hops."""
    strong = np.flatnonzero(hints[:, 2])
    if not len(strong):
        strong = np.flatnonzero(hints[:, 1])
    if not len(strong):
        return np.full(count, 200.0)
    pos = np.cumsum(spans)[strong] - 0.5 * spans[strong]
    t = np.arange(count) * 2 + 1
    idx = np.searchsorted(0.5 * (pos[:-1] + pos[1:]), t)
    return t - pos[idx]


def controls(kind, ctrl):
    joy = kind == "joy"
    add = [0.06, 0.24, 0.13, 0.12] if joy else [-0.25, 0.41, 0.12, -0.17]
    weight = 0.0 if joy else 0.15
    other = "playful" if joy else "serious"
    code = (1 - weight) * delivery_code(kind) + weight * delivery_code(other)
    return np.clip(ctrl + np.array(add, dtype="f"), -2, 2), code


def timing(kind, plain, hints, spans, rate):
    """Keep the supplied phonemes and rate. Add at most two hops per accent."""
    out = spans.copy()
    amount = 0.65 if kind == "joy" else 0.75
    for i in np.flatnonzero(hints[:, 2]):
        long = out[i] >= 7 and not (i < len(out) - 5 and hints[i + 2, 1])
        out[i] += round(amount * (2 if long else 1))
    if plain.startswith("ах, "):
        out[:4] = np.rint(np.array([10, 12, 9, 4]) * rate / 1.09)
    pause = np.rint(np.array([14, 5]) * rate * amount / 1.09)
    for match in re.finditer(r"[!?] ", plain):
        j = match.start()
        out[j : j + 2] = np.maximum(pause, out[j : j + 2])
    return out if out.sum() <= 2048 else spans


def soften_register(q, target, gate):
    """Limit median pitch on high, well-voiced elated phrases.

    Estimate the likely register on the coarse mel grid, before flow. The
    shift is uniform on fully voiced pairs so nearby differences survive.
    Low phrases and those with too few voiced pairs are unaffected.
    """
    voiced = (gate > 0.65) & (q[:, 2] > 0.32)
    if np.count_nonzero(voiced) < 3:
        return target
    mid = np.median(target[voiced, 0])
    drop = np.clip((mid - 0.42) * 0.94, 0.0, 0.28)
    if drop <= 0:
        return target
    out = target.copy()
    out[:, 0] = np.clip(target[:, 0] - drop * gate, -2.8, 2.8)
    out[:, 0] = q[:, 0] + np.clip(out[:, 0] - q[:, 0], -0.865, 0.85)
    return out


def contour(kind, q, phase, distance):
    """Steer the phrase toward the fitted profile without flattening syllables.

    Pitch is in 4 log(F0/245), energy is a log-mel proxy. Their learned means
    differ from the calibrated graph. Use local differences around its voiced
    median and bound movement in both directions to preserve the speaker.
    """
    joy = kind == "joy"
    level, energy = (basis(phase, distance) @ WEIGHTS[int(not joy)]).T
    gate = np.clip((q[:, 1] + 0.19) / 1.13, 0, 1)
    taps = np.array([1, 2, 3, 4, 5, 4, 3, 2, 1], "f") / 25
    smooth = np.convolve(np.pad(q[:, 0], 4, mode="edge"), taps, "valid")
    hit = np.exp(-0.5 * ((distance + 3) / 7) ** 2)
    voiced = q[q[:, 1] > 0.46, 0]
    mid = np.median(voiced) if len(voiced) else 0.0
    if joy:
        drift = np.clip(0.64 - mid, -0.34, 0.42)
        shift = (
            0.37 * (level - 0.97)
            + 0.88 * drift
            + 0.16
            + 0.52 * (hit - 0.46)
            + 0.33 * (smooth - mid)
        )
        shift = 0.94 * np.clip(np.minimum(shift, 1.53 - 0.93 * smooth), -0.91, 0.86)
        gain = 1.07 * (1.3 + 2.1 * (hit - 0.5) + 4.3 * (energy - 0.86))
    else:
        drift = np.clip(-0.05 - mid, -0.51, 0.39)
        shift = (
            0.62 * (level + 0.26)
            + 0.79 * drift
            + 0.60 * (hit - 0.4)
            + 0.23 * (smooth - mid)
        )
        shift = 0.79 * np.clip(np.maximum(shift, -1.64 - 0.84 * smooth), -0.93, 0.79)
        gain = 0.91 * (1.72 + 3.4 * (hit - 0.5) + 4.7 * (energy - 1.11))
    target = q.copy()
    target[:, 0] += gate * shift
    target[:, 0] = np.clip(target[:, 0], -2.8, 2.8)
    if joy:
        target = soften_register(q, target, gate)
    return target, gain, gate


def adjust(kind, plain, hints, spans, cond, prior, dialogue):
    """Apply a bounded residual upstream of the unchanged flow and vocoder."""
    q = dialogue.estimate(cond)
    phase = progress(plain, spans, len(q))
    distance = nearest(hints, spans, len(q))
    target, gain, gate = contour(kind, q, phase, distance)
    delta = (harmonics(target) - harmonics(q)) @ dialogue.response
    delta = np.clip(delta, -1.55, 1.55)
    if kind == "joy":
        shape = np.array([-0.7, -0.4, 0.6, 0.3, 0.1, 1.1, 0.7, -0.7]) * 1.24
    else:
        shape = np.array([0.5, 0.8, -0.3, 0.6, 1.0, 1.6, -0.3, -1.0]) * 0.84
    tilt = np.interp(np.arange(100), [0, 9, 18, 29, 46, 59, 78, 99], shape)
    db = np.clip(gain[:, None] + tilt, -3.0, 5.5) * gate[:, None]
    level = np.repeat(db, 2, axis=0).reshape(prior.shape).astype("f") * np.float32(
        0.5 * SIZE
    )
    return cond + delta[None, :, :256], prior + delta[None, :, 256:] + level
