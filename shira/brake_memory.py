"""Local enrollment and bounded acoustic template matching for stop experiments.

Requires explicit recordings for the two prompts. No microphone access,
external services or operating system actions. No raw waveform retention.
"""

from __future__ import annotations

import numpy as np

from .prefix import PACKET, Mel

BINS = 20
LENGTH = 38
SPEED = (0.68, 0.8, 0.91, 1.0, 1.1, 1.22, 1.36)


def speech_band(spec):
    # 16 ms step. Avoid absolute waveform level: use normalized spectrum
    # and the energy relative to the loudest part of this candidate.
    power = np.exp(spec.reshape(-1, 2, BINS, 2)).sum(axis=(1, 3))
    energy = power.sum(axis=-1)
    smooth = np.log1p(320 * power / np.maximum(energy[:, None], 1e-6))
    smooth -= smooth.mean(axis=1, keepdims=True)
    profile = smooth / np.maximum(0.1, np.linalg.norm(smooth, axis=1, keepdims=True))
    level = np.log(energy + 1e-5)
    return np.concatenate((profile, level[:, None]), axis=1).astype("f")


def enroll(x):
    if (
        not isinstance(x, np.ndarray)
        or x.ndim != 1
        or not 3200 <= len(x) <= 48000
        or x.dtype != np.dtype("<i2")
    ):
        raise ValueError("Expected a short 16 kHz enrollment")
    x = np.pad(x, (PACKET, PACKET + (-len(x)) % PACKET))
    a = speech_band(Mel().frames(x))
    level = a[:, -1]
    if float(np.abs(x.astype(np.int32)).max()) < 250:
        raise ValueError("Too quiet")
    voiced = np.flatnonzero(level >= level.max() - 5.2)
    first = max(0, int(voiced[0]) - 1)
    last = min(len(level), int(voiced[-1]) + 2)
    if not 7 <= last - first <= LENGTH:
        raise ValueError("Speak one word at a time")
    return a[first:last].copy()


def deform(reference, speed):
    n = round(len(reference) * speed)
    if not 6 <= n <= LENGTH:
        return None
    time = np.linspace(0, len(reference) - 1, n, dtype="f")
    i = time.astype(int)
    w = (time - i).astype("f")[:, None]
    y = (1 - w) * reference[i] + w * reference[np.minimum(i + 1, len(reference) - 1)]
    level = y[:, -1]
    y[:, :-1] /= np.maximum(0.1, np.linalg.norm(y[:, :-1], axis=1, keepdims=True))
    # Both fricative and vowel matter. Do not let silence at the edge of
    # a reference contribute high similarity when two floors look alike.
    weight = np.clip((level - level.max() + 7.0) / 4, 0.03, 1.0)
    weight /= weight.sum()
    contour = np.clip((level - level.max() + 5) / 5, 0, 1)
    padded = np.zeros((LENGTH, BINS + 2), "f")
    padded[-n:, :BINS] = weight[:, None] * y[:, :-1]
    padded[-n:, BINS] = weight
    padded[-n:, BINS + 1] = weight * contour
    return padded


class Memory:
    def __init__(self, examples, rates=SPEED):
        items = []
        for label, x in examples:
            if (
                label not in (0, 1, 2)
                or not 7 <= len(x) <= LENGTH
                or x.shape != (len(x), BINS + 1)
                or not np.isfinite(x).all()
            ):
                raise ValueError("Invalid reference")
            for rate in rates:
                row = deform(x, rate)
                if row is not None:
                    items.append((label, row))
        if not items or len(items) > 180:
            raise ValueError("Invalid number of commands")
        labels, weights = zip(*sorted(items, key=lambda pair: pair[0]), strict=True)
        self.labels = np.asarray(labels)
        self.y = np.stack(weights)
        self.inp = self.y[:, :, :BINS].reshape(len(items), -1).copy()
        self.lev = self.y[:, :, BINS].copy()
        self.ref = self.y[:, :, BINS + 1].copy()
        self.target = (self.ref**2 / np.maximum(1e-7, self.lev)).sum(axis=1)
        self.mel = Mel()
        self.reset()

    def reset(self):
        self.mel.reset()
        self.past = np.zeros((LENGTH + 2, BINS + 1), "f")
        self.past[:, -1] = -12.0

    def push(self, x):
        if (
            not isinstance(x, np.ndarray)
            or x.shape != (PACKET,)
            or x.dtype != np.dtype("<i2")
        ):
            raise ValueError("Expected one audio packet")
        return self.frames(speech_band(self.mel.frames(x)))

    def frames(self, a):
        self.past[:-2] = self.past[2:].copy()
        self.past[-2:] = a
        return self.match(np.stack([self.past[-LENGTH - 1 : -1], self.past[-LENGTH:]]))

    def match(self, windows):
        vals = windows[:, :, -1]
        # Last 256 ms cover the vowel on short words. Limit peak history
        # so previous words cannot increase the threshold without bound.
        peak = vals[:, -16:].max(1)
        strength = np.clip((vals - peak[:, None] + 5.0) * 0.2, 0, 1)
        cos = windows[:, :, :BINS].reshape(len(vals), -1) @ self.inp.T
        err = (
            (strength * strength) @ self.lev.T - 2 * strength @ self.ref.T + self.target
        )
        scores = cos - 0.44 * np.maximum(err, 0.0)
        scores[peak < -6.0] = -1.0
        return scores
