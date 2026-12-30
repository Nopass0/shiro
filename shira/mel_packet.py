"""One-turn prosody for short clauses committed as text arrives.

The worker briefly examines the *synthesized* samples at a confirmed comma.
Only two scalars survive into the next text request. No microphone signal or
speaker identity estimate is needed. All contour changes precede denoising.
"""

from __future__ import annotations

import numpy as np

from .mel_emphasis import automatic_mode
from .mel_links import E, F, edge, project, ramp
from .mel_rhythm import alternative

BREAKS = (",", ";", ":")
TAIL = 64 * 240  # Last 640 ms at the output rate of 24 kHz.


def terminal(text, mode, expression):
    """Only a natural connective can join two fragments of the same answer."""
    mark = text.rstrip()[-1:]
    if (
        mark in BREAKS
        and "+" not in text
        and "\u0301" not in text
        and automatic_mode(mode, expression) is None
    ):
        return mark
    return None


def observation(pcm):
    """Median pitch in semitones relative to 245 Hz and RMS in dBFS.

    A 3:1 average followed by a small smoothing filter is adequate to track
    this voice's fundamental. Use overlapping 40 ms frames and prefer the
    first strong normalized autocorrelation peak to its longer multiples.
    """
    count = min(len(pcm) // 240, TAIL // 240)
    if count < 9:
        return None
    y = pcm[-count * 240 :].astype("f") / 32768
    levels = 10 * np.log10(np.maximum(1e-12, np.mean(y.reshape(-1, 240) ** 2, 1)))
    z = y.reshape(-1, 3).mean(1)
    z = np.convolve(z, np.array([1, 4, 6, 4, 1], "f") / 16, mode="same")
    frames = np.lib.stride_tricks.sliding_window_view(z, 320)[::80]
    frames = frames - frames.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(frames, n=640, axis=1)
    corr = np.fft.irfft(np.square(np.abs(spectrum)), n=640, axis=1)[:, :71]
    power = np.cumsum(np.pad(frames**2, ((0, 0), (1, 0))), 1)
    lag = np.arange(corr.shape[1])
    denominator = power[:, 320 - lag] + power[:, 320:321] - power[:, lag]
    v = 2 * corr / np.maximum(1e-9, denominator)
    peaks = (v[:, 17:-1] >= v[:, 16:-2]) & (v[:, 17:-1] > v[:, 18:])
    best = np.where(peaks, v[:, 17:-1], 0.0).max(axis=1)
    candidates = peaks & (v[:, 17:-1] >= np.maximum(0.66, 0.91 * best[:, None]))
    voiced = candidates.any(axis=1) & (
        levels[2:-1] > max(-56.0, float(levels.max()) - 25)
    )
    select = np.flatnonzero(voiced)[-16:]
    if len(select) < 8:
        return None
    k = np.argmax(candidates[select], axis=1) + 17
    a, b, c = (v[select, k + i] for i in (-1, 0, 1))
    period = k + np.clip(0.5 * (a - c) / np.minimum(-0.001, a - 2 * b + c), -0.5, 0.5)
    pitch = float(np.median(12 * np.log2(8000.0 / (245 * period))))
    level = float(np.median(levels[select + 2]))
    return pitch, level


class Ending:
    """Cap transient state at one edge. Discard samples before handing off."""

    def __init__(self):
        self.samples = np.empty(0, "<i2")

    def add(self, pcm):
        rest = max(0, TAIL - len(pcm))
        self.samples = (
            np.concatenate((self.samples[-rest:], pcm)) if rest else pcm[-TAIL:].copy()
        )

    def finish(self):
        pcm, self.samples = self.samples, np.empty(0, "<i2")
        return observation(pcm)


def connective(text, style, enc, x):
    """Preserve the terminal clock. Only colour the last few letters."""
    comma, _ = alternative(text, style, enc)
    idx = np.arange(x.shape[1] - 1, -1, -1)
    window = (0.15 * ramp((14 - idx) / (14 * 0.54))).astype("f")[None, :, None]
    return x + window * (comma - x)


def control(q, *, outgoing, previous):
    """Blend the learned edge correction with a local pitch and level target."""
    steps = np.arange(len(q), dtype="f")
    shift, gain = edge(q, steps, not outgoing)
    # A short or whispered edge can lack reliable evidence for the regressor.
    amount = 0.66 if outgoing else 0.08
    pitch = (np.zeros_like(steps) + shift) * amount
    level = (np.zeros_like(steps) + gain) * amount
    if outgoing:
        pts = np.flatnonzero((q[:, 1] > 0.18) & (q[:, 2] > -0.49))
        if len(pts) < 8:
            return pitch, level
        near = pts[-7:]
        center = np.median(near)
        f, e = np.median(q[near], axis=0)[[0, 2]] * [F, E]
        taper = ramp((steps - center + 15) / 13) * np.clip((q[:, 1] + 0.4) / 1.16, 0, 1)
        pitch += taper * np.clip((-0.4 - f) * 0.62, 0.0, 2.2)
        level += taper * np.clip((14.5 - e) * 0.83, 0.0, 4.4)
        return np.clip(pitch, -1.9, 3.35), np.clip(level, -2.8, 5.0)
    if previous is None or not np.isfinite(previous).all():
        return pitch, level
    used = np.flatnonzero((q[:36, 1] > 0.12) & (q[:36, 2] > -0.40))[:8]
    if len(used) < 4:
        return pitch, level
    point = np.median(q[used], axis=0)
    onset = ramp((np.mean(used) + 17 - steps) / 14)
    confident = ramp((q[:, 1] + 0.38) / 0.95) * ramp((q[:, 2] + 1.10) / 0.95)
    gain_gate = onset * ramp((q[:, 2] + 1.3) / 1.0)
    # cl15's latent level and pitch have a fixed offset from PCM values.
    # Allow an upward step of roughly a semitone and a small gain rebound.
    target = np.clip(previous[0], -4.8, 3.0) + 1.05
    delta = np.clip(target - point[0] * 4.328 - 0.45, -5.0, 2.1)
    db = np.clip(previous[1] + 35.42 + 1.6 - point[2] * 13.57, -10.5, 2.5)
    pitch += 0.73 * onset * (0.3 + 0.7 * confident) * delta
    level += 0.45 * gain_gate * db
    return np.clip(pitch, -2.6, 1.0), np.clip(level, -3.15, 1.3)


def apply(dialogue, cond, prior, *, outgoing, previous):
    q = dialogue.estimate(cond)
    shift, gain = control(q, outgoing=outgoing, previous=previous)
    return project(dialogue, q, shift, gain, cond, prior)
