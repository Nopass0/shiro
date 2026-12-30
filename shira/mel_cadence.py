"""Small pre-flow cadence controls for the calibrated cl15 voice.

The fitted projection predicts *relative* semitones and dB on a falling
sentence ending. It never generates sound on its own. Its output is gated by
voicing, temporal support and phrase evidence before the existing cl15
harmonic response. bench.voice_cadence_fit reproduces all 60 coefficients.
"""

from __future__ import annotations

import re

import numpy as np

from .mel_links import VOWELS, E, F, curve, project, ramp

COEFFICIENTS = np.asarray(
    [
        [0.12672067, 0.04885707],
        [-0.55126, -0.21463308],
        [0.023153255, -1.1774985],
        [-0.16320254, 0.013457333],
        [0.0969834, 0.11826029],
        [-0.103263125, -0.11141453],
        [-0.27577633, 0.346393],
        [-0.23547249, 0.032951135],
        [0.570114, 0.12889199],
        [0.10586854, -0.18013276],
        [-0.018572183, 0.3693347],
        [0.106573984, -0.04787385],
        [-0.25584704, -0.15601605],
        [-0.23137629, -0.14589347],
        [0.0070778355, 0.5838711],
        [-0.11126348, 0.02471893],
        [0.4049233, -0.69657534],
        [0.041991983, 0.5683004],
        [-0.41035154, -0.22801302],
        [0.0015129878, 0.29849434],
        [0.040673077, -0.11482745],
        [-0.14182937, -0.07036768],
        [-0.08349628, -0.07524156],
        [0.47348508, 1.0148695],
        [-0.2118363, 0.21073647],
        [-0.09879218, 0.06106634],
        [-0.007465879, 0.32290617],
        [0.031274404, 0.023196375],
        [0.06288611, -0.11547969],
        [0.32264414, 0.16893123],
    ],
    dtype="f",
)


def confidence(q):
    return ramp((q[:, 1] + 0.11) / 0.91) * ramp((q[:, 2] + 0.48) / 0.94)


def register(q):
    """Middle register and loudness reference within one utterance."""
    n = len(q)
    if n < 42:
        return None
    w = confidence(q)
    t = np.arange(n, dtype="f") - n
    body = (t >= 4 - n) & (t < -22) & (w > 0.61)
    tail = (t > -24) & (w > 0.61)
    if body.sum() < 8 or tail.sum() < 4:
        return None
    f = curve(q[:, 0] * F, w, 3)
    level = curve(q[:, 2] * E, w, 3)
    base = float(np.median(f[body]))
    gain = float(np.median(level[body]))
    return f, level, base, gain, w, t, body, tail


def features(q, plain, track):
    """Time-local and whole-phrase interactions for the terminal contour."""
    f, level, base, gain, w, t, _, tail = track
    rel = f - base
    dy = level - gain
    raw = q[:, 0] * F
    # Only the interior and last 31 rows are used. Extend both endpoints
    # on the derivative to keep the start independent of a wraparound.
    slope = (np.roll(f, -2) - np.roll(f, 2)) * 0.25
    slope[:2] = slope[2]
    slope[-2:] = slope[-3]
    local = f - curve(f, w, 10)
    narrow = raw - f
    phase = np.clip((t + 15) / 14, -1, 1)
    power = curve(level, w, 9)
    span = float(np.median(f[tail])) - base
    low = float(np.mean(f[tail] < -5.4))
    duration = tail.sum() / 15.0
    length = np.clip((len(q) - 130) / 90.0, -1, 1)
    end = plain[:-1]
    vowel = float(bool(end) and end[-1] in VOWELS)
    pair = float(
        end.endswith(
            ("ие", "ия", "ее", "ую", "ию", "ии", "ая", "ое", "ье", "ья", "ей", "ой")
        )
    )
    emphatic = float(plain.endswith("!"))
    one = np.ones_like(raw)
    x = [
        one,
        rel * 0.15,
        dy * 0.15,
        local * 0.55,
        narrow,
        slope,
        phase,
        phase**2,
        phase * rel * 0.18,
        w - 0.7,
        (power - level) * 0.2,
        np.maximum(-rel - 5.0, 0.0) * 0.4,
        np.maximum(local, 0.0),
        np.maximum(dy, 0.0) * 0.23,
        np.minimum(0.0, f + 5.0) * 0.25,
        np.maximum(f - 1.0, 0.0) * 0.29,
        np.minimum(0.0, dy + 6.0) * 0.15,
        one * 0.33 * base,
        one * 0.18 * span,
        one * duration,
        one * low,
        one * vowel,
        one * pair,
        one * emphatic,
        one * length,
        phase * pair,
        one * base * 0.2 * duration,
        rel * 0.15 * pair,
        dy * 0.08 * vowel,
        w * q[:, 3],
    ]
    return np.column_stack(x).astype("f")


def attack(q, hints, spans):
    """Soften oversized first peaks relative to subsequent voiced material."""
    stressed = np.flatnonzero(hints[:, 2])
    if not len(stressed) or len(q) < 46:
        return None
    j = int(stressed[0])
    centre = 0.5 * (spans[:j].sum() + 0.5 * spans[j])
    if centre > 38:
        return None
    w = confidence(q)
    if w.sum() < 22:
        return None
    k = np.arange(len(q), dtype="f")
    voiced = (w > 0.5) & (k > 6) & (k < len(q) - 5)
    centre = max(centre, 5.0)
    main = voiced & (k >= centre - 7) & (k < centre + 12)
    if voiced.sum() < 15 or main.sum() < 3:
        return None
    f = curve(q[:, 0] * F, w, 3)
    peak = int(np.argmax(np.where(main, f, -1e6)))
    right = voiced & (k > peak) & (k < peak + 15)
    body = voiced & (k > peak + 9)
    if right.sum() < 2 or body.sum() < 9:
        return None
    excess = f[peak] - np.median(f[body])
    strength = ramp((f[peak] - 2.3) / 2.3) * ramp((excess - 2.4) / 2.6)
    if strength < 0.02:
        return None
    width = 5.0 + 1.8 * (k > peak)
    bell = np.exp(-0.5 * ((k - peak) / width) ** 2)
    envelope = bell * w * strength * ramp((len(q) - k - 6.0) / 12.0)
    return -1.4 * envelope, -0.5 * envelope


def landing(q, plain):
    """Avoid a long low buzz without flattening every falling cadence."""
    track = register(q)
    if track is None:
        return None
    f, _, base, _, w, t, _, tail = track
    level = np.median(f[tail])
    deep = np.sum(tail & (f < -5.2) & (f < base - 5.0))
    amount = ramp((base - level - 3.8) / 2.7) * ramp((deep - 3) / 4)
    if amount < 0.02:
        return None
    y = features(q, plain, track) @ COEFFICIENTS
    end = ramp((t + 31) / 16)
    support = (0.7 + 0.3 * w) * ramp((q[:, 1] + 0.2) / 0.85)
    a = curve(y[:, 0], w, 4)
    pitch = np.clip(a + 0.18 * np.maximum(0.0, base - 3.0 - f), 0, 2.7)
    db = np.clip(curve(y[:, 1], w, 5), -0.6, 1.7)
    return pitch * amount * end * support, 0.25 * db * amount * end * support


_SUFFIX = re.compile(r" ([а-яё]{2,}(?:ние|ния|нию|ция|ции))[.!]$")


def timing(plain, hints, spans, rate):
    """Cap rare long consonants around a weak pair of final vowels.

    Preserve the two terminal vowels and punctuation exactly. A short word,
    lexical accent on the pair or a normal duration needs no change.
    """
    hit = _SUFFIX.search(plain)
    if hit is None or len(hit[1]) < 6 or hints[-3:-1, 2].any():
        return spans
    scale = rate / 1.09
    start = max(len(spans) - 7, hit.start(1))
    part = spans[start:-3].astype(float)
    if part.sum() < 34 * scale or part.max() < 11 * scale:
        return spans
    part[-1] = min(part[-1], 7 * scale)
    part[:-1] = np.minimum(part[:-1], 9 * scale)
    # Leave onset detail in place when there is an extreme timing anomaly.
    original = spans[start:-3]
    part = np.maximum(part, original * 0.5)
    out = spans.copy()
    out[start:-3] = np.diff(np.rint(np.cumsum(part)), prepend=0)
    return out


def adjust(mode, dialogue, plain, hints, spans, cond, prior, *, protect_end=False):
    q = dialogue.estimate(cond)
    change = attack(q, hints, spans)
    if change is not None:
        if mode == "restrained":
            change = change[0] * 0.56, change[1] * 0.56
        cond, prior = project(dialogue, q, *change, cond, prior)
    if mode == "attack" or protect_end:
        return cond, prior
    if change is not None:
        q = dialogue.estimate(cond)
    change = landing(q, plain)
    if change is None:
        return cond, prior
    if mode == "restrained":
        change = change[0] * 0.48, change[1] * 0.48
    return project(dialogue, q, *change, cond, prior)
