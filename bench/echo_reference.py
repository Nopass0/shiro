"""Frozen one-delay comparator from Shiro revision 315f5f9."""

import numpy as np

from shira.duplex import SILENCE


class Echo:
    """Estimate playback delay and one reflected copy. No microphone history on disk.

    An arbitrary room impulse response needs a full acoustic echo canceller.
    Input and reference are packets timestamped on the same 16 kHz clock.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.history = np.zeros(8192, np.float32)
        self.evidence = 0
        self.last_delay = None
        self.gain = 0.0
        self.age = 1000

    def filter(self, mic, ref):
        x = np.asarray(mic, dtype=np.float32)
        n = len(x)
        self.history[:-n] = self.history[n:]
        self.history[-n:] = ref
        energy = float(x @ x)
        self.age += 1
        if self.history.max() < 100 and self.history.min() > -100:
            self.evidence = 0
            return np.asarray(mic, "<i2"), False, 0.0
        if energy < n * 75**2:
            return SILENCE, False, 0.0
        buf = self.history
        a = np.correlate(buf, x, mode="valid")
        squares = np.empty(len(buf) + 1, dtype=np.float64)
        squares[0] = 0
        np.cumsum(buf**2, dtype=np.float64, out=squares[1:])
        den = squares[n:] - squares[:-n]
        corr = a / np.sqrt(energy * np.maximum(den, n * 48**2))
        pos = int(np.argmax(np.abs(corr)))
        score = abs(float(corr[pos]))
        gain = float(a[pos] / max(1.0, den[pos]))
        delay = len(buf) - pos - n
        known = self.age < 28 and self.last_delay is not None and self.evidence >= 2
        if score > 0.9 and den[pos] > n * 75**2 and abs(gain) < 3.5:
            same = self.last_delay is not None and abs(self.last_delay - delay) <= 3
            if same:
                self.evidence = min(12, self.evidence + 1)
                self.gain = 0.77 * self.gain + 0.23 * gain
            elif not known or score > 0.98:
                self.gain = gain
                self.evidence = 1
            if same or self.evidence == 1:
                self.last_delay = delay
                self.age = 0
        if known:
            center = len(buf) - n - self.last_delay
            # Use the previously identified acoustic path when two voices mix.
            # Fitting the gain on the mixture would suppress the near-end voice.
            p = center
            if abs(pos - center) <= 5 and score > 0.67:
                p = pos
            g = self.gain
            if score > 0.90 and abs(pos - center) < 4:
                g = gain
            residual = x - g * buf[p : p + n]
            diff = float(residual @ residual)
            if diff > 1.35 * energy:
                residual = x
            elif diff < max(n * 92**2, energy * 0.006):
                return SILENCE, True, score
        elif score > 0.52 and den[pos] > n * 60**2:
            residual = x - gain * buf[pos : pos + n]
            if residual @ residual < max(n * 94**2, energy * 0.012):
                return SILENCE, True, score
        else:
            return np.asarray(mic, "<i2"), False, score
        return np.clip(residual, -32768, 32767).astype("<i2"), False, score
