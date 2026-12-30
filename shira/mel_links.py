"""Boundary-aware continuation for cl15 paragraphs.

The 44 coefficients are fitted by bench.voice_links_fit. They map each edge
of a split clause to a *relative* pitch and level change. The graph computes
all features before denoising, without waiting for the next audio buffer.
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from .mel_boundaries import _JOIN, gaps
from .mel_dialogue import SIZE, harmonics
from .mel_rhythm import alternative

F = np.float32(12.0 / (4.0 * np.log(2)))
E = np.float32(13.57)
WEIGHTS = np.asarray(
    [
        [
            [3.40992, 2.34247],
            [-1.12895, -0.29985],
            [0.62966, -3.18095],
            [0.30807, 0.36633],
            [0.32352, 0.83385],
            [-0.25131, -0.39537],
            [-0.08487, 0.48802],
            [-0.05185, -0.22672],
            [-0.90862, -1.23993],
            [0.36683, 0.60635],
            [-0.15293, 1.05552],
        ],
        [
            [-0.30803, -0.27404],
            [-1.32952, -0.0838],
            [-0.16977, -2.23493],
            [-0.13004, -0.18635],
            [0.05145, -0.19745],
            [-0.21073, 0.37437],
            [-0.26701, 0.47268],
            [0.00835, 1.02325],
            [0.19351, -0.1847],
            [0.23385, -0.65527],
            [0.43352, 0.38757],
        ],
    ],
    dtype="f",
)
VOWELS = "аеёиоуыэюя"
HARD = "тчкпсфцшщхжбгд"
SHORT = re.compile(r"(?<![+а-яё])о (?=[мвнбстрпкгдцж])")


def features(q, incoming):
    """Use up to 40 nearby pairs, without requiring word/phone alignment."""
    y = q[:40] if incoming else q[::-1][:40]
    indices = np.flatnonzero((y[:, 1] > 0.12) & (y[:, 2] > -0.41))
    if len(indices) < 10:
        return None
    focus = indices[:7]
    center = focus.mean()
    track = y[indices][:, [0, 2]] * np.array([F, E], dtype="f")
    pitch, energy = np.median(track[:7], axis=0)
    before, volume = np.median(track[7:16], axis=0)
    middle = float(np.median(track[7:26, 0]))
    spread, loudness = np.std(track, axis=0)
    clarity = y[focus, 3].mean()
    x = np.array(
        [
            1.0,
            0.28 * pitch,
            0.12 * energy - 1.50,
            0.30 * before,
            0.13 * volume - 1.86,
            0.50 * spread,
            0.20 * loudness,
            0.30 * middle,
            0.10 * center,
            clarity,
            0.016 * (min(len(q), 130) - 87),
        ],
        "f",
    )
    return x, center, pitch


def restore(text, boundaries):
    """Only high-confidence missing beats, away from authored punctuation."""
    places = []
    for gap in gaps(text):
        i = gap.offset
        if i < 7 or len(text) - i < 25 or (places and i - places[-1] < 28):
            continue
        if any(c in ",.!?:" for c in text[max(0, i - 14) : i + 24]):
            continue
        # «хотя бы» usually means "at least", not a subordinate clause.
        although = gap.right == "хотя" and gap.following != "бы"
        if boundaries.logit(gap) >= (1.80 if although else 2.20):
            places.append(i)
    for i in reversed(places):
        text = text[:i] + "," + text[i:]
    return text


def preposition(text, controls, enc, x):
    """Auxiliary contour for standalone о, with no new spoken positions."""
    if not SHORT.search(text):
        return x
    other, _ = alternative(SHORT.sub("+о ", text), controls, enc)
    result = x.copy()
    for match in SHORT.finditer(text):
        i = len(text[: match.start()].replace("+", ""))
        columns = np.arange(max(0, i - 1), i + 3)
        blend = np.asarray([0.50, 1.0, 0.71, 0.27], "f")[-len(columns) :]
        result[:, columns] += (
            0.31 * blend[None, :, None] * (other[:, columns] - x[:, columns])
        )
    return result


def encode(text, controls, enc, x):
    """Keep the same letter positions and stress metadata as the main pass."""
    out = preposition(text, controls, enc, x)
    if text.startswith(("ог+о,", "ог+о!")):
        # «ого» is often predicted with /v/, as in the Russian genitive
        # -ого. Borrow the frication cue at the middle consonant only.
        y, _ = alternative("+ох+о" + text[4:], controls, enc)
        out = out.copy()
        weights = np.array([0.28, 0.98, 0.24], "f")[None, :, None]
        out[:, :3] = x[:, :3] + weights * (y[:, :3] - x[:, :3])
    n = len(text.replace("+", ""))
    if text.endswith("но?") and n > 7:
        # A weak vowel often disappears in «…удобно?». Use an internal
        # vowel as an acoustic hint. No extra letters enter the decoder.
        y, _ = alternative(text[:-3] + "н+о, да?", controls, enc)
        out = out.copy()
        weights = np.array([0.24, 0.63, 0.89], "f")[None, :, None]
        out[:, -4:-1] += weights * (y[:, n - 4 : n - 1] - out[:, -4:-1])
    return out


def clock(text, spans, rate, boundaries):
    """Keep prepositions and small groups together. Preserve punctuation."""
    plain = text.replace("+", "")
    scale = rate / 1.09
    out = spans.copy()
    for gap in gaps(plain):
        i = gap.offset
        if i < 6 or spans[i] <= 4.25 * scale:
            continue
        if gap.left in _JOIN and spans[i] <= 4:
            continue
        confidence = np.clip((boundaries.logit(gap) + 1.15) / 2.0, 0, 1)
        cap = 4.25 + 14.0 * confidence**2
        out[i] -= round(0.74 * max(0, spans[i] - cap * scale))
        if (
            len(gap.left) >= 4
            and len(gap.right) >= 3
            and gap.left[-1] in VOWELS
            and gap.right[0] in VOWELS
        ):
            out[i] = max(out[i], min(5, spans[i]))
    for match in SHORT.finditer(text):
        i = len(text[: match.start()].replace("+", ""))
        if not i:
            continue
        amount = min(2, max(0, out[i - 1] - 3))
        out[i - 1] -= amount
        out[i] += amount
    for gap in gaps(plain):
        i = gap.offset
        a, b = gap.left, gap.right
        if len(a) >= 2 and len(b) >= 2 and spans[i] >= 6 and out[i] < spans[i]:
            out[i] += round((spans[i] - out[i]) * 0.40)
        # Two consecutive vowels need enough time for distinct onsets.
        if a in ("и", "а", "я", "у") and b[0] in VOWELS and len(b) >= 4:
            out[i] = max(out[i], round(2.5 * rate / 1.09))
        if a in ("в", "к", "с") and b[0] in VOWELS and len(b) >= 6:
            if i >= 3 and len(gap.previous) >= 2:
                out[i - 2] = max(out[i - 2], round(2.2 * rate / 1.09))
            out[i + 1] = max(out[i + 1], min(out[i + 1] + 2, round(9.8 * rate / 1.09)))
        if b == "о" and i >= 4 and a[-1] in "лмнр" and len(a) >= 3:
            out[i - 1] = max(out[i - 1], round(9 * scale))
            out[i] = round(2 * scale)
            out[i + 1] = min(round(12 * scale), out[i + 1])
    if text.startswith(("ог+о,", "ог+о!")):
        out[:3] = np.rint(np.array([14, 10, 17]) * scale)
    if text.endswith("но?") and len(plain) > 7:
        out[-3:] = np.maximum(out[-3:], np.rint(np.array([5, 7, 8]) * scale))
    return out if out.sum() < 2048 else spans


def noise_order(old, new):
    """Keep one seeded Gaussian row per frame across local timing corrections.

    Reuse the overlapping centre of each grapheme. Fill newly opened slots
    with the unused part of the original draw, then draw more rows only
    if needed. The indices depend on durations, never on the random values.
    Hence a sample without replacement from i.i.d. rows stays i.i.d.
    """
    if np.array_equal(old, new):
        return None
    source = np.r_[0, np.cumsum(old)]
    target = np.r_[0, np.cumsum(new)]
    count = (max(source[-1], target[-1]) + 1) // 2
    order = np.full(2 * ((target[-1] + 1) // 2), -1, dtype="i4")
    available = np.ones(2 * count, dtype=bool)
    for i, (a, b) in enumerate(zip(old, new, strict=True)):
        n = min(a, b)
        if n < 1:
            continue
        start = source[i] + (a - n) // 2
        end = target[i] + (b - n) // 2
        order[end : end + n] = np.arange(start, start + n)
        available[start : start + n] = False
    missing = order < 0
    order[missing] = np.flatnonzero(available)[: missing.sum()]
    return count, order


def ramp(t):
    x = np.clip(t, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@lru_cache(maxsize=24)
def _kernel(half):
    points = np.arange(-half, half + 1, dtype="f") / half
    shape = (1 - points * points) ** 2
    shape.setflags(write=False)
    return shape


def _extend(x, half):
    # 1-D edge replication. Avoid two generic np.pad calls per prosody
    # feature. The buffer belongs to this request alone.
    out = np.empty(len(x) + 2 * half, dtype=x.dtype)
    out[:half] = x[0]
    out[-half:] = x[-1]
    out[half:-half] = x
    return out


def curve(values, w, half):
    """Compact support biweight mean. Empty regions cannot emit sound."""
    kernel = _kernel(half)
    z = np.convolve(_extend(w, half), kernel, "valid")
    y = np.convolve(_extend(values * w, half), kernel, "valid")
    return y / np.maximum(0.01, z)


def edge(q, steps, incoming):
    u = features(q, incoming)
    if u is None:
        return 0.0, 0.0
    row, k, old = u
    pitch, gain = row @ WEIGHTS[int(incoming)]
    distance = (steps if incoming else len(q) - 1 - steps) - k
    window = ramp(1.0 - (distance - 3.5) / 14.0)
    if incoming:
        shift = np.clip(0.78 * pitch, -1.9, 0.5)
        db = np.clip(0.72 * gain, -2.1, 1.15)
    else:
        shift = np.clip(0.67 * pitch + 0.33 * max(-2.5 - old, -1.0), -1.0, 3.55)
        db = np.clip(gain, 0.0, 4.4)
    return 0.85 * window * shift, 0.82 * window * db


def control(q, plain, spans, *, incoming, outgoing):
    steps = np.arange(len(q), dtype="f")
    f, v, e, _ = q.T
    x = f * F
    weight = np.clip((v + 0.1) / 0.82, 0, 1) * np.clip((e + 0.52) / 0.89, 0, 1)
    shift = np.zeros_like(f)
    level = np.zeros_like(f)
    if incoming:
        a, b = edge(q, steps, True)
        shift += a
        level += b
    if outgoing:
        a, b = edge(q, steps, False)
        shift += a
        level += b
    if len(steps) >= 30:
        # Preserve the overall rise and fall. Tame only narrow excursions.
        body = curve(x, weight, 15)
        micro = curve(x, weight, 4)
        wide = curve(x, weight, 29)
        local = micro - body
        active = x[weight > 0.56]
        if len(active) > 24:
            movement = np.sign(local) * np.maximum(abs(local) - 1.5, 0.0)
            carry = 0.26 * (wide - np.median(wide)) - 0.18 * local - 0.67 * movement
            ceiling = max(1.15, float(np.median(active)) + 1.95)
            diff = np.maximum(0, x - ceiling)
            upper = np.clip(2.16 * np.tanh(diff / 2.16) - diff, -2.25, 0.0)
            delta = 0.37 * np.clip(carry, -1.7, 1.3) + 0.51 * upper
            gate = ramp((len(steps) - 8 - steps) / 22.0) if plain.endswith("?") else 1.0
            shift += delta * gate
            level += (
                weight
                * gate
                * 0.44
                * np.clip(0.44 * E * (curve(e, weight, 16) - e), -2.9, 2.6)
            )
    # The last vowel after a consonant can be weak and unvoiced. Exclude silence
    # and leave the clock alone to avoid an extra whispered vowel at the end.
    if not outgoing and len(plain) >= 3 and plain[-1] in ".!":
        tail = len(q) - 1 - steps
        taper = ramp((tail - 2.0) / 2.0) * ramp((14.0 - tail) / 4.5)
        weak = ramp((e + 1.50) / 0.94) * ramp((1.14 - e) / 0.96)
        db = 6.2 if plain[-2] in VOWELS and plain[-3] in HARD else 3.15
        level += db * taper * weak
    if "о " in plain:
        edges = np.r_[0, np.cumsum(spans)]
        for match in SHORT.finditer(plain):
            a, b = edges[match.start() : match.start() + 2]
            taper = ramp(1.0 - (abs(steps - (a + b) / 4.0) - (b - a) / 7.0) / 3.7)
            level += 1.90 * weight * taper
    return np.clip(shift, -2.25, 3.45) * weight, np.clip(level, -2.4, 6.2) * np.clip(
        (e + 1.80) / 0.91, 0, 1
    )


def contrast(q, hints, spans, weight, steps):
    """Emphasize stressed vowels gently and preserve phrase-scale motion."""
    x = q[:, 0] * F
    active = weight > 0.56
    direction = np.zeros_like(steps)
    level = np.zeros_like(steps)
    if active.sum() > 24:
        whole = curve(x, weight, 35)
        local = curve(x, weight, 13)
        relative = 0.14 * (whole - np.median(whole[active])) + 0.24 * (local - whole)
        spread = np.percentile(x[active], 90) - np.percentile(x[active], 10)
        direction += np.clip((9.4 - spread) / 4, 0.0, 1.0) * relative
    stressed = np.flatnonzero(hints[:, 2] > 0.5)
    if len(stressed) < 3:
        return direction, level
    # A grapheme and a pitch peak can be a few frames apart. Find the
    # voiced centre near the grapheme before deciding how much to lift.
    bounds = np.r_[0, np.cumsum(spans)] * 0.5
    means = []
    for i in stressed:
        center = (bounds[i] + bounds[i + 1]) * 0.5
        mass = np.exp(-0.5 * (abs(steps - center) / 3.8) ** 2) * weight
        voiced = float(mass.sum())
        if voiced < 1.2:
            continue
        where = float((mass @ steps) / voiced)
        note = float((mass @ x) / voiced)
        energy = float((mass @ (q[:, 2] * E)) / voiced)
        means.append((i, where, note, energy))
    if len(means) < 3:
        return direction, level
    indices, at, notes, loud = np.asarray(means).T
    baseline = np.interp(at, steps, curve(x, weight, 21))
    strong = np.clip((19 - loud) * 0.08, 0.08, 0.65)
    strong *= np.clip((2.0 - (notes - baseline)) * 0.5, 0, 1.2)
    lengths = spans[indices.astype(int)]
    strong *= np.clip((lengths + 1) / 11, 0.2, 1.3)
    strong += 0.22 * np.r_[np.diff(at) > 32, True]
    offset = steps[:, None] - at[None, :]
    # Slight rise before the vowel's centre and a smaller following fall.
    rise = np.exp(-0.5 * ((offset + 0.6) / 4.9) ** 2)
    fall = np.exp(-0.5 * ((offset - 6.0) / 7.0) ** 2)
    direction += ((rise - 0.48 * fall) @ strong) * 0.69
    level += (weight * (np.exp(-0.5 * (offset / 4.9) ** 2) @ strong) * 0.32).astype("f")
    return direction, level


def continuation(q, plain, hints, spans, incoming, outgoing):
    """Keep most of the edge correction. Taper the interior on long turns."""
    shift, level = control(q, plain, spans, incoming=incoming, outgoing=outgoing)
    t = np.arange(len(q), dtype="f")
    edge_weight = np.zeros_like(t)
    if incoming:
        edge_weight += ramp(1.0 - (t - 7) / 18)
    if outgoing:
        edge_weight += ramp(1.0 - (len(q) - 8 - t) / 18)
    amount = 0.58 + 0.26 * np.minimum(1.0, edge_weight)
    shift *= amount
    level *= np.minimum(1.0, amount + 0.15)
    if len(q) < 48:
        return shift, level
    weight = np.clip((q[:, 1] + 0.1) / 0.82, 0, 1) * np.clip(
        (q[:, 2] + 0.52) / 0.89, 0, 1
    )
    direction, volume = contrast(q, hints, spans, weight, t)
    level += volume
    gate = ramp((len(q) - 9 - t) / 24) if plain.endswith("?") else 1.0
    delta = 0.68 * np.clip(direction, -1.4, 1.6) * weight * gate
    delta -= 0.12 * weight * gate
    shift += delta.astype("f")
    if plain.endswith("но?") and len(plain) > 7:
        # Move towards the question peak before silence, keeping the
        # unvoiced consonants free of spurious harmonics.
        tail = len(q) - 1 - t
        taper = ramp((tail - 2) / 2.6) * ramp((23.0 - tail) / 7)
        weak = ramp((q[:, 2] + 1.5) / 1.25) * ramp((1.0 - q[:, 2]) / 0.82)
        level += 3 * taper * weak
        floor = np.clip(-0.22 * F - q[:, 0] * F, 0.0, 3.0)
        voiced = np.clip((q[:, 1] + 0.05) / 0.90, 0, 1)
        shift += taper * voiced * floor * 0.65
        shift += 2.1 * np.exp(-0.5 * ((tail - 14) / 4.9) ** 2) * voiced
    if not incoming:
        # Preserve the onset supplied by the desktop voice.
        keep = ramp((t - 6) / 11.0)
        shift *= keep
        level *= keep
    return np.clip(shift, -2.25, 3.45), np.clip(level, -2.4, 6.2)


def apply(dialogue, plain, hints, spans, cond, prior, *, incoming, outgoing):
    q = dialogue.estimate(cond)
    shift, level = continuation(q, plain, hints, spans, incoming, outgoing)
    return project(dialogue, q, shift, level, cond, prior)


def project(dialogue, q, shift, level, cond, prior, *, limit=1.3):
    """Apply semitone and dB targets before flow, sharing the cl15 response."""
    target = q.copy()
    target[:, 0] += shift / F
    move = np.clip(
        (harmonics(target) - harmonics(q)) @ dialogue.response, -limit, limit
    )
    curve, bands = move[None, :, :256], move[:, 256:].reshape(-1, 100)
    taps = np.asarray([1, 2, 3, 4, 5, 4, 3, 2, 1], "f") / 25
    pad = np.pad(bands, ((0, 0), (4, 4)), mode="edge")
    baseline = np.lib.stride_tricks.sliding_window_view(pad, 9, axis=1) @ taps
    delta = (0.91 * bands - 0.22 * baseline).reshape(prior.shape)
    return cond + 0.91 * curve, prior + delta + (level * SIZE * 0.5).astype("f")[
        None, :, None
    ]
