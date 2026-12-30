"""Quiet, optional pickup breath inside a predicted silent interval.

The cl15 clock may put punctuation several frames away from the actual
energy trough. Use voicing and local context to locate the trough, keep
both edges clear and never add samples to the time line.
"""

from __future__ import annotations

import hashlib
from typing import NamedTuple

import numpy as np

from .mel_dialogue import BOUNDARY, CENTRES, SIZE, mix_pause
from .vocos import HOP, RADIUS

STYLES = ("joy", "playful", "calm", "annoyed", "surprised", "sad")
CHANCE = 0.29
# Approximate tilt of 12 quiet training gaps after the same vocoder.
_TILT = np.interp(
    CENTRES,
    [55, 150, 270, 500, 830, 1260, 1740, 2450, 3420, 4600, 7800, 11500],
    [-22, -16, -10, -3, -2, 0.3, 0.2, 0.7, 0.4, -1, -2.3, -3.6],
)


class Gap(NamedTuple):
    start: int
    energy: np.ndarray


def noise(model, n, rng):
    """Time warp one low-rank stochastic breath before vocoder inference."""
    t = np.linspace(0, 1, n, dtype="f")
    # The derivative is at least 0.795 on [0,1].
    phase = t + (0.12 + rng.random() * 0.085) * t * (1 - t)
    index = (len(model.breath) - 1) * phase
    i = np.minimum(index.astype(int), len(model.breath) - 2)
    mix = (index - i).astype("f")[:, None]
    base = model.breath[i] + mix * (model.breath[i + 1] - model.breath[i])
    z = rng.standard_normal((n, 8), dtype="f")
    beta = np.sqrt(1 - model.rho**2)
    for j in range(1, n):
        z[j] = model.rho * z[j - 1] + beta * z[j]
    details = np.clip(z @ model.basis, -1.6, 1.6)
    fine = rng.standard_normal(base.shape, dtype="f")
    log = base + 0.32 * 0.73 * details + 0.41 * 0.73 * model.noise * fine
    power = np.exp(np.clip(2 * (log + SIZE * _TILT), -40, 12)).astype("f")
    amplitude = np.maximum(0, np.sin(np.pi * t)) ** 1.5
    skew = 0.42 + rng.random() * 0.26
    envelope = amplitude * np.clip(1 + skew * (0.5 - t), 0.45, 1.5)
    power *= envelope[:, None]
    power[[0, -1]] = 0
    return power


def candidates(plain, spans, db, voiced):
    """Only contiguous quiet runs covering the punctuation centre."""
    reference = float(np.percentile(db, 90))
    end = np.cumsum(spans)
    for match in BOUNDARY.finditer(plain):
        i = match.start()
        if i < 10 or len(plain) - i < 13:
            continue
        a = int(end[i] - spans[i])
        b = int(end[i + 1])
        if b - a < 12 or a < 12 or b + 12 > len(db):
            continue
        start, stop = a - 3, b + 4
        quiet = (db[start:stop] < reference - 30) & (voiced[start:stop] < 0.32)
        jumps = np.diff(np.r_[False, quiet, False].astype(np.int8))
        edges = np.flatnonzero(jumps).reshape(-1, 2) + start
        centre = (a + b) // 2
        for left, right in edges:
            length = right - left
            if length < 13 or not left + 1 < centre < right - 1:
                continue
            score = min(length, 24) + i * 1.5 / len(plain)
            if plain[i] == "!":
                score += 1.5
            yield score, int(left), int(right)


def pickup(model, plain, spans, style, cond, prior):
    """Place at most one optional breath using only existing silent frames."""
    if style not in STYLES or not BOUNDARY.search(plain):
        return None
    if len(plain) != len(spans) or np.any(spans < 0):
        return None
    key = hashlib.blake2b((style + "/" + plain).encode(), digest_size=8)
    rng = np.random.default_rng(int.from_bytes(key.digest(), "big"))
    if rng.random() >= CHANCE:
        return None
    n = int(spans.sum())
    if n < 37 or n > 2048 or prior.size != ((n + 1) // 2) * 200:
        return None
    mel = prior.reshape(-1, 100)[:n] * 2 - 2
    db = 10 * np.log10(np.exp(np.clip(2 * mel, -40, 20)).sum(1) + 1e-12)
    voiced = np.repeat(model.estimate(cond)[:, 1], 2)[:n]
    if len(voiced) != n or not np.isfinite(db).all():
        return None
    chosen = max(candidates(plain, spans, db, voiced), default=None)
    if chosen is None:
        return None
    _, left, right = chosen
    size = min(right - left - 3, int(rng.integers(18, 24)))
    offset = max(left + 1, right - size - 2 - int(rng.integers(0, 2)))
    power = noise(model, size, rng)
    ref = np.percentile(db[max(left - 48, 0) : right + 48], 85)
    target = -28.25 + rng.uniform(-2.0, 0.2) + np.clip(ref, 21, 31)
    energy = 10 * np.log10(power.sum(1) + 1e-12)
    power *= np.float32(10 ** ((target - np.percentile(energy, 90)) / 10))
    # Fade further where speech begins emerging in the model's own clock.
    mask = np.clip((ref - db[offset : offset + size] - 26) / 13, 0, 1)
    power *= (0.46 + 0.54 * mask)[:, None]
    peak = float(power.sum(1).max())
    if peak > 2.25:
        power *= np.float32(2.25 / peak)
    return Gap(offset, power)


def render(vocoder, block, pcm, left, start, end, pause):
    """Keep the vocoder receptive field from changing neighbouring speech.

    Decode one short variant from the same local context and crossfade
    strictly inside the predicted gap. Use absolute output positions so
    that a boundary between streamed chunks cannot restart the fade.
    """
    position, air = pause
    stop = position + len(air)
    a, b = max(start, position), min(end, stop)
    if b <= a:
        return pcm
    # Convolution halo plus the centred inverse STFT's overlapping frames.
    lo = max(left, position - RADIUS - 1)
    hi = min(left + len(block), stop + RADIUS + 2)
    variant = block[lo - left : hi - left].copy()
    mix_pause(variant, lo, pause)
    wet = vocoder.render(variant)[(a - lo) * HOP : (b - lo) * HOP]
    dry = pcm[(a - left) * HOP : (b - left) * HOP]
    i = np.arange((a - position) * HOP, (b - position) * HOP, dtype="f")
    distance = np.minimum(i, len(air) * HOP - 1 - i)
    x = np.clip(distance / (1.75 * HOP), 0, 1)
    weight = x * x * (3 - 2 * x)
    dry += weight * (wet - dry)
    return pcm
