"""Causal acoustic echo removal for the desktop speech loop.

Jointly estimate a short list of delayed loudspeaker paths. Never train from
a microphone block that a near-end voice dominates. Sample history is local,
bounded, reset on device changes, and never persisted. NumPy only.
"""

from __future__ import annotations

import numpy as np

BLOCK = 512
HISTORY = 8192
MAX_PATHS = 4
ZERO = np.zeros(BLOCK, dtype="<i2")
ZERO.flags.writeable = False


def power(x):
    return float(x @ x)


def fit(history, x, delays):
    # Positive ridge keeps the coefficients bounded when adjacent speech
    # samples are strongly correlated. The basis never includes future data.
    stop = len(history) - len(x)
    delays = np.array(sorted({d for d in delays if 0 <= d <= stop}), np.int32)
    matrix = np.stack([history[stop - d : stop - d + len(x)] for d in delays])
    gram = matrix @ matrix.T
    gram.flat[:: len(gram) + 1] += max(2500.0 * len(x), 0.0003 * float(gram.max()))
    weights = np.linalg.solve(gram, matrix @ x)
    return x - weights @ matrix, delays, weights


class Paths:
    def __init__(self):
        self.reset()

    def reset(self):
        self.history = np.zeros(HISTORY, np.float32)
        self.delays = np.empty(0, np.int32)
        self.weights = np.empty(0, np.float32)
        self.age = 100
        self.lock = 0
        self.anchor = -1
        self.reused = 0

    def update(self, x, energy):
        buf = self.history
        n = len(x)
        end = len(buf) - n
        # Validate cached paths on the new packet. In a fixed room most
        # packets then need no delay search or least squares solve.
        known = self.age < 26 and self.lock >= 2
        if known:
            previous = self.subtract(x)
            previous_cost = power(previous)
            if previous_cost < max(n * 84**2, 0.001 * energy):
                self.age = 0
                self.reused += 1
                return ZERO, True, 1.0 - previous_cost / energy
        sq = np.empty(len(buf) + 1, np.float64)
        sq[0] = 0
        np.cumsum(buf**2, dtype=np.float64, out=sq[1:])
        den = sq[n:] - sq[:-n]
        norm = 1 / np.sqrt(np.maximum(den, n * 96**2))
        corr = np.correlate(buf, x, "valid") * norm
        selected = int(np.argmax(np.abs(corr)))
        anchor = end - selected
        score = abs(float(corr[selected])) / energy**0.5
        gain = float(corr[selected] * norm[selected])
        stable = abs(anchor - self.anchor) <= 5 and self.age < 26
        if score < 0.7 or abs(gain) > 2.5 or den[selected] < n * 90**2:
            return self.project(x, energy, known, score)
        delays = []
        chosen = selected
        residual = x
        diff = energy
        for index in range(MAX_PATHS):
            d = end - chosen
            delays.extend([d - 1, d, d + 1])
            new, taps, weights = fit(buf, x, delays)
            cost = power(new)
            if cost >= diff * 0.98 and index:
                break
            residual, diff, best_t, best_w = new, cost, taps, weights
            if diff < max(n * 80**2, energy * 0.0025):
                break
            # Find the next image of the same sound in the residual.
            a = max(0, selected - 1250)
            b = min(end, selected + 680)
            s = np.correlate(buf[a : b + n], residual, "valid") * norm[a : b + 1]
            m = int(np.argmax(np.abs(s)))
            chosen = a + m
            if abs(s[m]) < max(0.34 * diff**0.5, 0.032 * energy**0.5):
                break
        # Double talk with an unvoiced consonant can account for only a
        # small fraction of the channel energy. Keep the coherent remainder
        # in the ASR pre-roll while vetoing an echo-only VAD trigger.
        if diff <= max(n * 100**2, energy * 0.035) and power(best_w) < 8:
            if (
                known
                and stable
                and diff > max(n * 85**2, 0.002 * energy)
                and previous_cost < max(2.1 * diff, n * 180**2)
            ):
                return self.quiet(previous, score)
            # Store only observed paths. A high-energy near speaker prevents
            # adapting the playback profile to that speaker.
            self.anchor = anchor
            self.lock = min(8, self.lock + 1) if stable else 1
            self.age = 0
            self.delays, self.weights = best_t, best_w
            return self.quiet(residual, score)
        return self.project(x, energy, known, score)

    def quiet(self, residual, score):
        if power(residual) > BLOCK * 78**2:
            return np.clip(residual, -32768, 32767).astype("<i2"), True, score
        return ZERO, True, score

    def subtract(self, x):
        end = HISTORY - len(x)
        return x - self.weights @ np.stack(
            [self.history[end - d : end - d + len(x)] for d in self.delays]
        )

    def project(self, x, energy, known, score):
        if known:
            pred = self.subtract(x)
            cost = power(pred)
            if cost < max(len(x) * 92**2, 0.025 * energy):
                return self.quiet(pred, score)
            if cost < 1.08 * energy:
                x = pred
        return np.clip(x, -32768, 32767).astype("<i2"), False, score

    def filter(self, mic, ref):
        if len(mic) != BLOCK or len(ref) != BLOCK:
            raise ValueError("expected one synchronized 32 ms packet")
        self.history[:-BLOCK] = self.history[BLOCK:]
        self.history[-BLOCK:] = ref
        self.age += 1
        if self.history.max() < 100 and self.history.min() > -100:
            self.lock = 0
            return np.asarray(mic, "<i2"), False, 0.0
        x = np.asarray(mic, np.float32)
        energy = power(x)
        if energy < BLOCK * 60**2:
            return np.asarray(mic, "<i2"), False, 0.0
        return self.update(x, energy)
