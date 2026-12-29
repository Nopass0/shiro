"""Experimental NumPy-only voiced-harmonic correction for log mel [time,100].

This is an offline test, not part of the desktop voice path. It uses the
24 kHz Vocos mel convention, before playback gain. A block needs one original
frame on each side for exact agreement with whole-sentence filtering.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12
LOG = np.float32(20 / np.log(10.0))


def _db(x):
    return 10 * np.log10(np.maximum(x, EPS))


def ramp(x, lo, hi):
    y = np.clip((x - lo) / (hi - lo), 0, 1)
    return y * y * (3 - 2 * y)


def _middle(x):
    padded = np.pad(x, 1, mode="edge")
    a, b, c = padded[:-2], x, padded[2:]
    return np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))


class MelBank:
    """Analytical 24 kHz, FFT 1024, 100 HTK triangles. No external weights."""

    def __init__(self, fb=None):
        frequency = np.arange(513) * (24000 / 1024)
        if fb is None:
            edges = 700 * np.expm1(np.linspace(0, np.log1p(12000 / 700), 102))
            left = (frequency[:, None] - edges[:-2]) / np.diff(edges)[:-1]
            right = (edges[2:] - frequency[:, None]) / np.diff(edges)[1:]
            fb = np.maximum(0, np.minimum(left, right))
        fb = np.asarray(fb, np.float32)
        if fb.shape != (513, 100) or not np.isfinite(fb).all() or np.min(fb) < 0:
            raise ValueError("expected 100 nonnegative Vocos filters")
        self.width = fb.sum(0)
        if np.min(self.width) <= 0:
            raise ValueError("empty mel band")
        self.center = frequency @ fb / self.width
        self.low = self.band(100, 1800)
        self.body = self.band(160, 2400)
        self.presence = self.band(2000, 4000)
        self.hf = self.band(4000, 10000)
        self.air = self.band(8000, 11600)

    def band(self, lo, hi):
        return (self.center >= lo) & (self.center < hi)

    def power(self, x):
        # Approximation under constant magnitude over each filter support.
        return np.exp(2 * x) / self.width


class Harmonics:
    """Energy and comb gated modification. No added noise or randomness."""

    def __init__(self):
        self.bank = bank = MelBank()
        self.pitch = np.arange(130, 433, 3, dtype=np.float32)
        freq = bank.center.astype(np.float32)
        self.bins = (freq >= 150) & (freq < 2100)
        phase = 2 * np.pi * freq[self.bins, None] / self.pitch[None]
        basis = np.cos(phase)
        basis -= basis.mean(0)
        self.basis = basis / np.linalg.norm(basis, axis=0)
        self.taper = ramp(freq, 70, 180) * (1 - ramp(freq, 1900, 3500))
        self.top = ramp(freq, 4700, 8100)
        self.log_width = np.log(bank.width)
        kernel = np.exp(-0.5 * (np.arange(-8, 9, dtype=np.float32) / 2.1) ** 2)
        self.kernel = kernel / kernel.sum()

    def prepare(self, mel):
        x = np.asarray(mel, dtype=np.float32)
        if (
            x.ndim != 2
            or x.shape[1] != 100
            or not len(x)
            or not np.isfinite(x).all()
            or x.min() < -40
            or x.max() > 20
        ):
            raise ValueError("expected finite Vocos log mel [frames,100]")
        power = self.bank.power(x)
        total = np.maximum(power.sum(1), EPS)
        low = power[:, self.bank.low].sum(1) / total
        high = power[:, self.bank.hf].sum(1) / total
        level = _db(total)
        density = x - self.log_width
        padded = np.pad(density, ((0, 0), (8, 8)), mode="symmetric")
        smooth = (
            np.lib.stride_tricks.sliding_window_view(padded, 17, axis=1) @ self.kernel
        )
        fine = density - smooth
        use = fine[:, self.bins]
        coefficients = (use @ self.basis) / np.maximum(
            np.linalg.norm(use, axis=1, keepdims=True), EPS
        )
        best = coefficients.argmax(1)
        corr = coefficients[np.arange(len(x)), best]
        freq = self.pitch[best]
        confidence = ramp(corr, 0.24, 0.56)
        # Local energy on the original Vocos scale. Strong fricatives, quiet
        # transitions and unpitched passages should not receive extra gain.
        energy = (
            ramp(level, 11, 18) * ramp(low, 0.32, 0.70) * (1 - ramp(high, 0.045, 0.20))
        )
        gate = energy * confidence * _middle(confidence)
        air = _db(power[:, self.bank.air].sum(1) / total)
        return x, power, low, level, gate, freq, corr, fine, air

    def apply(self, mel, amount=0.18, treble=2.5, *, selective=False):
        if not (-0.35 <= amount <= 0.35 and 0 <= treble <= 4):
            raise ValueError("out-of-range harmonic correction")
        x, power, _, _, gate, _, _, fine, air = self.prepare(mel)
        if selective:
            # Clean upper bands are a reason to leave the frame untouched.
            gate *= ramp(air, -38, -32)
        # Compensate approximate low-band energy for every affected frame.
        residual = np.float32(amount) * gate[:, None] * np.clip(fine, -1.6, 1.3)
        weight = power * self.taper
        shift = 0.5 * np.log(
            np.maximum((weight * np.exp(2 * residual)).sum(1), EPS)
            / np.maximum(weight.sum(1), EPS)
        )
        lower = self.taper * (residual - shift[:, None])
        attenuation = gate * ramp(air, -41, -31) * np.float32(treble) / LOG
        return np.asarray(x + lower - attenuation[:, None] * self.top, np.float32)


def quiet_gaps(db):
    """Whole-sentence internal quiet runs with nearby spoken material on both sides."""
    db = np.asarray(db)
    quiet = db < -19
    # Bridge up to three very short excursions within a pause.
    for a, b in np.flatnonzero(np.diff(np.r_[False, ~quiet, False])).reshape(-1, 2):
        if a and b < len(db) and b - a <= 3:
            quiet[a:b] = True
    for i, j in np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2):
        if j - i < 12 or i < 12 or j > len(db) - 12:
            continue
        if max(db[max(i - 24, 0) : i]) < -8 or max(db[j : j + 24]) < -8:
            continue
        yield int(i), int(j)


def air_regions(mel, engine):
    """Locate existing low-level, aperiodic energy, without inferring a human breath."""
    x, power, _, db, _, _, corr, _, _ = engine.prepare(mel)
    db = db - np.percentile(db, 90)
    high = _db(power[:, engine.bank.hf].sum(1) / np.maximum(power.sum(1), EPS))
    flat = _db(power).mean(1) - _db(power.mean(1))
    support = (corr < 0.5) & (high > -27) & (high < -3) & (flat > -16)
    return x, db, support


def preserve_air(mel, engine, limit_db=6):
    """Optional offline lift confined to existing noise in a very quiet internal gap.

    It never adds a waveform or makes new pauses. Requires both spoken flanks.
    """
    if not 0 <= limit_db <= 6:
        raise ValueError("pause gain out of bounds")
    x, db, support = air_regions(mel, engine)
    gain = np.zeros(len(x), np.float32)
    for i, j in quiet_gaps(db):
        t = np.arange(i + 2, j - 2)
        if len(t) < 10 or len(t) > 58:
            continue
        z = db[t]
        # Avoid amplifying a silent tail, a sibilant or an already audible gap.
        if np.percentile(z, 90) > -37 or np.max(z) > -28:
            continue
        candidates = support[t] & (z > -50) & (z < -34)
        if candidates.sum() < 3:
            continue
        runs = [
            t[a:b]
            for a, b in np.flatnonzero(
                np.diff(np.r_[False, candidates, False])
            ).reshape(-1, 2)
            if b - a >= 3
        ]
        if not runs:
            continue
        # Raise one continuous patch with a cosine taper at both ends.
        span = max(
            runs, key=lambda idx: float(np.mean(db[idx])) + min(len(idx), 8) * 0.25
        )
        peak = min(float(limit_db), max(0.0, -35 - float(np.max(db[span]))))
        phase = (np.arange(len(span)) + 0.5) / len(span)
        gain[span] = peak * np.sin(np.pi * phase) ** 2
    return x + gain[:, None] / LOG, gain
