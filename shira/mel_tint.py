"""Frozen cl15 syllable-conditioned spectral correction, applied before flow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mel_cadence import confidence
from .mel_dialogue import CENTRES, SIZE
from .mel_edges import suggest
from .mel_emphasis import SOURCE
from .mel_links import project

VERSION = "shiro-tint-1"
NODES = np.array(
    [
        140,
        245,
        400,
        580,
        790,
        1050,
        1360,
        1680,
        2080,
        2520,
        3050,
        3760,
        4650,
        5670,
        6860,
        8240,
        9850,
        11450,
    ],
    dtype="f",
)
_IDX = np.interp(CENTRES, NODES, np.arange(len(NODES)))
PAINT = np.maximum(
    0.0, 1.0 - np.abs(np.arange(len(NODES))[None, :] - _IDX[:, None])
).astype("f")
CLASSES = ("аоуэыёиеяю", "мнлрй", "взж", "пбтдкг", "сфхцчшщ", "ьъ")
_VOWELS = ("ая", "оё", "ую", "ыи", "еэ")
_GROUPS = _VOWELS + CLASSES[1:]
# 1.45 mel frames of smoothing. Keep the filter on the coarser 18-band grid.
_KERNEL = np.exp(-0.5 * (np.arange(-6, 7) / 1.45) ** 2)
_KERNEL /= _KERNEL.sum()
PROFILES = {
    "body": (0.0, 0.0, 1.0),
    "steady": (0.68, 0.30, 1.24),
    "edge": (0.68, 0.30, 0.0),
}


def design(chars, hints, q):
    """74 fixed effects from timing hints, phonetic family and acoustic state."""
    key, sonority, energy, tilt = q.T
    family = np.column_stack([np.isin(chars, list(x)) for x in _GROUPS]).astype("f")
    vowel = family[:, :5].sum(1)
    consonant = family[:, 5:].sum(1)
    voice = np.clip((sonority + 0.1) / 0.81, 0, 1) * np.clip(
        (energy + 0.54) / 0.72, 0, 1
    )
    loud = np.clip(energy - 0.55, -1, 1)
    strength = np.maximum(sonority - 0.1, 0.0)
    alpha, _, stress, _ = hints.T
    global_ = np.column_stack(
        [
            np.ones(len(q)),
            vowel,
            consonant,
            voice,
            vowel * voice,
            consonant * voice,
            alpha,
            stress,
            stress * voice,
            key,
            np.clip(key, 0, 1.7),
            np.clip(key, -1.7, 0),
            tilt,
            loud,
            key * voice,
            loud * voice,
            tilt * voice,
            voice * (1 - vowel),
            strength * 0.5,
        ]
    )
    features = np.column_stack(
        [
            global_,
            family,
            family * voice[:, None],
            family * loud[:, None],
            family * key[:, None],
            family * tilt[:, None],
            family[:, :5] * stress[:, None],
        ]
    )
    return np.clip(features, -2.0, 2.0).astype("f")


@dataclass(frozen=True)
class Tint:
    source: str
    weights: np.ndarray

    def __post_init__(self):
        w = self.weights
        if (
            self.source != SOURCE
            or w.shape != (74, len(NODES))
            or w.dtype != np.float32
            or not np.isfinite(w).all()
            or np.max(abs(w)) > 12.0
        ):
            raise ValueError("incompatible spectral model")

    @classmethod
    def load(cls, path, source):
        if source != SOURCE or not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as d:
            if d["source"].item() != source or d["version"].item() != VERSION:
                return None
            return cls(source, d["weights"])

    def residual(self, chars, hints, q, gain):
        strength = np.clip((q[:, 2] + 0.75) / 0.62, 0, 1)
        bands = (
            np.clip((design(chars, hints, q) @ self.weights) * gain, -2.8, 3.2)
            * strength[:, None]
        )
        pad = np.pad(bands, ((6, 6), (0, 0)), mode="edge")
        frames = np.lib.stride_tricks.sliding_window_view(pad, 13, axis=0)
        coarse = (frames @ _KERNEL).astype("f")
        return coarse @ PAINT.T

    def adjust(
        self, tag, dialogue, plain, hints, spans, cond, prior, *, protect_end=False
    ):
        attack, release, gain = PROFILES[tag]
        if not len(spans) or len(plain) != len(hints) or len(spans) != len(plain):
            return cond, prior
        n = int(spans.sum())
        if not 1 < n <= 2048 or prior.size != ((n + 1) // 2) * 200:
            return cond, prior
        q = dialogue.estimate(cond)
        if attack:
            move = suggest("edges", q, plain, hints, spans, protect_end)
            if move is not None:
                move[: len(move) // 2] *= attack
                move[len(move) // 2 :] *= release
                cond, prior = project(dialogue, q, move[:, 0], move[:, 1], cond, prior)
        if not gain:
            return cond, prior
        ix = np.repeat(np.arange(len(spans)), spans)
        if n % 2:
            ix = np.append(ix, ix[-1])
        expanded = np.repeat(q, 2, axis=0)
        delta = self.residual(np.array(list(plain))[ix], hints[ix, :4], expanded, gain)
        # A two-frame prior is half the log-amplitude residual.
        return cond, prior + np.float32(SIZE * 0.5) * delta.reshape(prior.shape)


FREQ = CENTRES.astype("f")[None]
HIGH = np.clip((FREQ - 3400) / 1950, 0, 1)


class Resonance(Tint):
    lift = True

    def residual(self, chars, hints, q, gain):
        delta = super().residual(chars, hints, q, gain)
        voiced = confidence(q)[:, None]
        f0 = np.float32(245.0) * np.exp(np.clip(q[:, :1] * 0.25, -1.1, 1.1))
        # Preserve the first harmonic, then gently attenuate the high noise
        # floor. Both terms vanish for unvoiced sibilants and quiet pauses.
        shift = np.exp(-0.5 * ((f0 - FREQ) / 55.0) ** 2)
        delta = delta * (1.0 - 0.88 * voiced * shift)
        delta -= 1.1 * voiced * HIGH
        if self.lift:
            delta += 0.55 * np.exp(-0.5 * ((f0 - FREQ) / 58.0) ** 2) * voiced
        return np.clip(delta, -3.4, 3.2)


def profile_path(base):
    """Prefer the active runtime, with a fallback for a source checkout."""
    local = base / "voice_tint.npz"
    if local.is_file() or base.parts[-2:] != (".local", "models"):
        return local
    return base.parent.parent / "models" / local.name
