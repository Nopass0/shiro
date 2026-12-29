"""One causal 32 ms mic frame to a reversible playback level prediction."""

from __future__ import annotations

import math

import numpy as np

WIDTH = 15
CONTEXT = 4
SIZE = WIDTH * CONTEXT


class History:
    """Only summaries of past frames, never raw voice or future samples."""

    def __init__(self):
        self.x = np.zeros((CONTEXT, WIDTH), np.float32)
        self.noise = 60.0
        self.old = 0.0

    def reset(self):
        self.x.fill(0)
        self.noise = 60.0
        self.old = 0.0

    def push(self, pcm, probability, echo, ttl, quality, ref):
        x = np.asarray(pcm, np.float32)
        r = np.asarray(ref, np.float32)
        if x.shape != (512,) or r.shape != (512,):
            raise ValueError("32 ms required")
        p = float(probability)
        energy = float(x @ x)
        rms = math.sqrt(1 + energy / 512)
        ref_rms = math.sqrt(1 + float(r @ r) / 512)
        a, b = x[:-1], x[1:]
        # Similarity with one and sixteen samples of delay, spectral tilt,
        # crest and within-block change are invariant to constant gain.
        norm = energy + 512
        self.x[:-1] = self.x[1:]
        self.x[-1] = (
            p,
            math.log((p + 0.002) / (1.002 - p)),
            p - self.old,
            float(echo),
            ttl * 0.25,
            min(1, max(-1, quality)),
            math.log(rms),
            math.log(rms / self.noise),
            math.log(rms / ref_rms),
            float(a @ b) / norm,
            float(x[:-16] @ x[16:]) / norm,
            float(x[:-48] @ x[48:]) / norm,
            float(x[:256] @ x[:256]) / norm,
            min(15, max(float(x.max()), -float(x.min())) / rms),
            np.count_nonzero(a * b < 0) / 511,
        )
        if p < 0.15 and not echo:
            self.noise += (0.07 if rms < self.noise else 0.025) * (rms - self.noise)
        self.old = p
        return self.x.reshape(-1)


class GainHint:
    """One bounded request to lower playback volume, with a refractory period.

    This cannot start or stop any command, activate ASR, or alter the mic PCM.
    """

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.a, self.b, self.c, self.d, self.cut = (
                z[k].astype(np.float32) for k in ("a", "b", "c", "d", "cut")
            )
        n = self.b.size
        if not (
            1 <= n <= 64
            and self.a.shape == (SIZE, n)
            and self.b.shape == self.c.shape == (n,)
            and self.d.shape == self.cut.shape == ()
            and all(
                np.isfinite(a).all() for a in (self.a, self.b, self.c, self.d, self.cut)
            )
        ):
            raise ValueError("invalid gain hint weights")
        self.history = History()
        self.reset()

    def reset(self):
        self.history.reset()
        self.refractory = 0

    def push(self, pcm, probability, echo, ttl, quality, ref, playing):
        v = self.history.push(pcm, probability, echo, ttl, quality, ref)
        if self.refractory > 0:
            self.refractory -= 1
            return False
        if not playing or echo:
            return False
        score = np.tanh(v @ self.a + self.b) @ self.c + self.d
        if score < self.cut:
            return False
        self.refractory = 16
        return True
