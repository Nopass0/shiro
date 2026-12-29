"""Compact, graph-specific calibration of the Russian voice.

The acoustic model remains frozen. The profile contains a style offset and a
regularized readout from its text encoder, with no reference audio, text, or
speaker embeddings. Only NumPy is used during playback.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .mel import SPEECH

STYLES = tuple(SPEECH)
WIDTH = 256
FEATURES = 12 + 21 + WIDTH
VERSION = "shiro-prosody-1"


def timing_features(hints, encoded, predicted):
    """Return contextual features and the original clock at default speed."""
    h = np.asarray(hints, dtype=np.float32)
    x = np.asarray(encoded, dtype=np.float32)
    d = np.asarray(predicted, dtype=np.float32).reshape(-1)
    if h.shape != (len(d), 12) or x.shape != (len(d), WIDTH):
        raise ValueError("incompatible timing features")
    alpha, vowel, strong, punct = h[:, :4].T
    base = np.maximum(2 * alpha, np.expm1(np.clip(d + 2, 0, 4.2)) * 1.09)
    left = (h[:, 4] < 0.2) & (h[:, 4] > 0)
    right = (h[:, 5] < 0.2) & (h[:, 5] > 0)
    first = (h[:, 8] == 0).astype(np.float32)
    last = (h[:, 8] == 1).astype(np.float32)
    u = np.log1p(base) - 2
    f = np.stack(
        (
            u,
            u**2 / 2,
            np.ones_like(u),
            first,
            last,
            left,
            right,
            alpha * u,
            vowel * u,
            strong * u,
            punct * u,
            punct * (1 - last),
            alpha * right * strong,
            alpha * right * vowel,
            h[:, 6] * alpha,
            h[:, 7] * alpha,
            h[:, 7] * strong,
            h[:, 7] * vowel,
            h[:, 7] * punct,
            h[:, 7] * (1 - alpha),
            h[:, 6] * (1 - alpha),
        ),
        axis=1,
    )
    return np.concatenate((h, f, x * 0.15), 1), base


@dataclass(frozen=True)
class VoiceProfile:
    source: str
    offsets: np.ndarray
    clock: np.ndarray
    influence: float
    level: float

    def __post_init__(self):
        if (
            len(self.source) != 64
            or any(c not in "0123456789abcdef" for c in self.source)
            or self.offsets.shape != (len(STYLES), 4)
            or self.clock.shape != (FEATURES,)
            or not 0 < self.level <= 1.0
            or not 0 <= self.influence <= 1.0
            or not np.all(np.abs(self.offsets) <= 2)
            or not np.all(np.abs(self.clock) <= 1)
        ):
            raise ValueError("invalid speech profile")

    def controls(self, kind, requested):
        """Keep the requested strength, emotional state and manual pitch."""
        return np.clip(requested + self.offsets[STYLES.index(kind)], -2.0, 2.0)

    def timing(self, hints, encoded, predicted):
        """Read out a bounded residual. Keep isolated short answers as trained."""
        if not self.influence or len(hints) < 14:
            return predicted
        f, base = timing_features(hints, encoded[0], predicted)
        correction = np.clip(f @ self.clock, -0.24, 0.30) * self.influence
        target = np.clip(base + (base + 2) * correction, 2 * hints[:, 0], 64)
        # Return to the original units. The rate slider is applied downstream.
        return np.log1p(target[None] / 1.09) - 2

    @classmethod
    def load(cls, path: Path, source: str):
        """Loading a different checkpoint must not enable a stale profile."""
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as p:
            if p["version"].item() != VERSION or p["source"].item() != source:
                return None
            if tuple(p["styles"].tolist()) != STYLES:
                return None
            return cls(
                source,
                p["offsets"].astype(np.float32),
                p["clock"].astype(np.float32),
                float(p["influence"].item()),
                float(p["level"].item()),
            )
