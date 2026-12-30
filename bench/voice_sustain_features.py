"""Bounded, phase-aware end-window spectral correction on cl15's native frame clock."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from shira.mel_dialogue import CENTRES
from shira.mel_final import _PROTECTED, VOWELS
from shira.mel_links import ramp

LENGTH = 60
# Contiguous mel intervals, with overlapping smooth interpolation in synthesis.
FREQUENCIES = (0, 125, 500, 1060, 1910, 3470, 5950, 12500)
CENTERS = np.asarray([70, 280, 750, 1480, 2560, 4510, 8200], dtype="f")
CUTS = np.searchsorted(CENTRES, FREQUENCIES)
# Look back from the last reliably voiced point. Ignore most trailing silence.
OFFSETS = np.arange(-14, 4)
POSITIONS = np.arange(LENGTH)
ENDING = re.compile(r"[а-яё] ([+а-яё]{3,17})[.?!]$")
CLASSES = ("ао", "ую", "яе", "иы", "э")
CONSONANTS = ("рл", "мнй", "дбг", "ктп", "вфх", "зжсцшщч")
STOP = "кптдбгхфщшсзжцч"


def lookup(stressed):
    match = ENDING.search(stressed)
    if not match or match.start() < 3:
        return None
    raw = match[1]
    word = raw.replace("+", "")
    if (
        not 3 <= len(word) <= 15
        or word in _PROTECTED
        or raw.count("+") + raw.count("ё") != 1
        or sum(c in VOWELS for c in word) < 2
    ):
        return None
    accent = raw.index("+") if "+" in raw else raw.index("ё")
    letter = word[-1]
    if accent == len(word) - 1:
        return None
    if letter in VOWELS:
        kind = "pair" if word[-2] in VOWELS else "vowel"
    elif letter in STOP and word[-2] in VOWELS and accent < len(word) - 2:
        kind = "stop"
    else:
        return None
    return End(kind, word, accent)


@dataclass(frozen=True)
class End:
    kind: str
    word: str
    accent: int

    @property
    def vowel(self):
        return self.word[-2] if self.kind == "stop" else self.word[-1]

    def attributes(self):
        group = self.word[-3] if self.kind == "stop" else self.word[-2]
        after = sum(c in VOWELS for c in self.word[self.accent + 1 :])
        return np.asarray(
            [
                1.0,
                self.kind == "pair",
                after > 1,
                *(self.vowel in c for c in CLASSES),
                *(group in c for c in CONSONANTS),
                self.kind == "stop",
                self.word[-1] in "кг",
            ],
            dtype="f",
        )


@dataclass(frozen=True)
class Analysis:
    full: np.ndarray
    bands: np.ndarray
    last: int
    length: int

    def window(self):
        return self.bands[self.last + OFFSETS]


def profile(log_mel):
    if log_mel.shape != (LENGTH, 100):
        raise ValueError("need one full end window")
    spectral = np.exp(2 * np.clip(log_mel, -12.0, 6.0))
    broad = 10 * np.log10(spectral.sum(axis=1))
    ref = np.percentile(broad, 90)
    broad -= ref
    bands = 10 * np.log10(np.add.reduceat(spectral, CUTS[:-1], axis=1)) - ref
    bands = bands.astype("f")
    low = bands[:, 1]
    high = np.maximum(bands[:, -1], bands[:, -2])
    candidates = np.flatnonzero((broad >= -26.0) & (low >= -28.0) & (low > high + 1.0))
    if not candidates.size:
        return None
    end = int(candidates[-1])
    if not 5 <= LENGTH - end <= 24:
        return None
    gaps = np.flatnonzero(
        (POSITIONS < end) & ((broad < -28) | (low < -31) | (low < high - 1.5))
    )
    length = end - int(gaps[-1]) if gaps.size else end + 1
    if length < 4:
        return None
    return Analysis(broad, bands, end, length)


def cues(end, analysis):
    """Predict a smooth dB correction for an entire window, not one frame at a time."""
    unit = end.attributes()
    late = float(LENGTH - analysis.last)
    v = analysis.window()
    f = analysis.full[analysis.last + OFFSETS]
    # Levels of the source prediction relative to its own p90, robust to
    # delivery and to the gain at the sentence level.
    average = np.vstack([np.mean(v[a:b], 0) for a, b in [(4, 9), (9, 14)]])
    core = [-42.0, -14.0, -27.0, -33.0, -33.0, -42.0, -47.0]
    z = np.clip((average - np.asarray(core)) / 12.0, -2.0, 2.0)
    scalars = [
        np.clip((analysis.length - 12.0) / 10.0, -1.0, 1.0),
        np.clip((late - 10.0) / 4.0, -1.5, 1.5),
        np.clip((np.max(f[6:14]) + 12.0) / 6.0, -2.0, 2.0),
        np.clip(
            (float(f[10:14].mean()) - float(f[6:10].mean()) + 3.0) / 6.0, -2.0, 2.0
        ),
    ]
    return np.concatenate((unit, scalars, z.ravel())).astype("f")


def matrix():
    eye = np.eye(len(CENTERS))
    return np.array([np.interp(CENTRES, CENTERS, column) for column in eye], dtype="f")


BASIS = matrix()
KNOTS = np.asarray([-10.0, -5.0, -1.0, 2.0], np.float32)
WIDTHS = np.asarray([3.6, 2.5, 2.1, 1.2], np.float32)
PHASE = np.exp(-0.5 * ((OFFSETS[:, None] - KNOTS) / WIDTHS) ** 2)
PHASE = (PHASE / PHASE.sum(1, keepdims=True)).astype("f")
LIMITS = np.asarray([1.25, 3.35, 4.15, 4.85, 5.8, 5.1, 4.0], dtype="f")


def curve(end, analysis, prediction, strength):
    """Bound high-frequency and hiss changes more closely outside voiced frames."""
    if prediction.shape != (len(OFFSETS), len(CENTERS)):
        raise ValueError("unexpected end gain size")
    width = min(13, analysis.length)
    lead = ramp((OFFSETS + width) / max(3.0, width * 0.56))
    if end.kind == "stop":
        lead *= ramp((1.0 - OFFSETS) / 2.5)
    else:
        lead *= ramp((3.0 - OFFSETS) / 3.2)
    gain = np.clip(prediction * strength, -0.45 * LIMITS, LIMITS)
    return (gain * lead[:, None]).astype("f")
