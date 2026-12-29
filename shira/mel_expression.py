"""Small, cl15-specific pitch transport for voiced portions of an automatic reply.

Fit by bench.voice_expression. The active reader needs only NumPy. No
per-utterance audio or hidden features are stored between calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .mel_dialogue import harmonics

VERSION = "shiro-expression-1"
STYLES = ("neutral", "calm", "joy", "playful")
PITCH = np.array(
    [-1.48, -1.0, -0.60, -0.32, -0.12, 0.06, 0.20, 0.35, 0.50, 0.72, 1.0, 1.43],
    dtype="f",
)
PROGRESS = np.array([1 / 6, 0.5, 5 / 6], dtype="f")
MAPPING = {
    "neutral": "neutral",
    "curious": "playful",
    "joy": "joy",
    "playful": "playful",
    "annoyed": "joy",
    "surprised": "joy",
}


def progress(plain, spans, n):
    """Local position in each sentence, on the joint two-frame grid."""
    midpoints = 2 * np.arange(n) + 1
    edges = np.r_[0, np.cumsum(spans)]
    stops = np.flatnonzero(np.isin(list(plain), list(".!?")))
    if not len(stops) or stops[-1] != len(plain) - 1:
        stops = np.r_[stops, len(plain) - 1]
    which = np.minimum(
        len(stops) - 1, np.searchsorted(edges[stops + 1], midpoints, side="left")
    )
    start = edges[np.r_[0, stops[:-1] + 1][which]]
    end = edges[stops[which]]
    return np.clip((midpoints - start) / np.maximum(1, end - start), 0, 1)


@dataclass(frozen=True)
class Expression:
    source: str
    curves: np.ndarray

    def __post_init__(self):
        if (
            len(self.source) != 64
            or any(c not in "0123456789abcdef" for c in self.source)
            or self.curves.shape != (len(STYLES), len(PROGRESS), len(PITCH))
            or self.curves.dtype != np.float32
            or not np.all(np.abs(self.curves) <= 1.0)
        ):
            raise ValueError("invalid voice expression profile")

    @classmethod
    def load(cls, path: Path, source: str):
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as p:
            if p["version"].item() != VERSION or p["source"].item() != source:
                return None
            return cls(source, p["curves"])

    def offset(self, pitch, phase, style):
        idx = STYLES.index(MAPPING.get(style, "calm"))
        shifts = np.array([np.interp(pitch, PITCH, c) for c in self.curves[idx]])
        distance = np.abs((phase[None] - PROGRESS[:, None]) * 3)
        w = np.clip(1 - distance, 0, 1)
        return ((w * shifts).sum(0) / w.sum(0)).astype("f")

    def contour(self, plain, spans, q, style, amount=0.33):
        """Keep a slowly changing register across phonemes, leave silence alone."""
        t = progress(plain, spans, len(q))
        shift = np.float32(amount) * self.offset(q[:, 0], t, style)
        taps = np.array([1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1], "f") / 36
        shift = np.convolve(np.pad(shift, 5, mode="edge"), taps, "valid")
        gate = np.clip((q[:, 1] + 0.20) / 1.13, 0, 1)
        result = q.copy()
        result[:, 0] += np.clip(shift, -0.59, 0.42) * gate
        return result

    def adjust(self, plain, spans, cond, prior, dialogue, style):
        q = dialogue.estimate(cond)
        target = self.contour(plain, spans, q, style)
        delta = np.clip(
            (harmonics(target) - harmonics(q)) @ dialogue.response, -1.4, 1.4
        )
        return cond + delta[None, :, :256], prior + delta[None, :, 256:]


# An intent is a closed label supplied by Affect, never arbitrary synthesis
# instructions. These are interpolation targets, not additional speakers.
# Loud playfulness is never applied to a guarded or interrupted reply.
BLEND = {
    "внимательно": ("focused", 0.38),
    "с готовностью": ("curious", 0.44),
    "смущённо": ("calm", 0.55),
    "тепло": ("neutral", 0.48),
    "ободряюще": ("neutral", 0.32),
    "с лёгкой обидой": ("sad", 0.72),
    "с досадой": ("annoyed", 0.62),
    "настороженно": ("serious", 0.74),
    "осторожно": ("serious", 0.57),
    "осмотрительно": ("focused", 0.57),
    "собранно": ("focused", 0.74),
    "терпеливо": ("calm", 0.44),
    "с облегчением": ("joy", 0.33),
    "довольно": ("neutral", 0.37),
    "насторожившись": ("serious", 0.43),
    "прислушиваясь": ("calm", 0.41),
    "сдержанно": ("serious", 0.56),
}


def blend(profile, kind, controls, expression, tone, interpret):
    """Mix trained acting codes along with the four continuous style controls."""
    from .mel import delivery_code

    target, alpha = BLEND.get(expression.get("intent"), (kind, 0.0))
    if target == kind or expression.get("delivery") == "playful":
        return controls, None
    if kind == "calm" and target in ("curious", "joy"):
        # Calm states after errors or while waiting are not a victory cue.
        target = "neutral"
    _, raw = interpret(target, tone, {**expression, "intent": None, "delivery": target})
    other = profile.controls(target, raw)
    code = delivery_code(kind, 0.60 if kind == "playful" else 1.0)
    acting = delivery_code(target, 0.65 if target == "annoyed" else 1.0)
    return controls + alpha * (other - controls), code + alpha * (acting - code)
