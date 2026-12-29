"""Acoustic verification for read-only questions in one active slalom.

A constrained CTC decode may prefer the nearest game noun even when it has
very little evidence. Compare it against similar words and retain a soft
letter inventory. Never manufacture permission to move.
"""

import numpy as np

from .race_ear import ALPHABET, PHRASES, ctc, trim_outer_spaces
from .race_prefix import marginal

QUESTION = sum(PHRASES[:4], ())
RIVALS = tuple(
    "сколько " + n
    for n in (
        "пешек",
        "шагов",
        "рывков",
        "мешков",
        "прыжков осталось",
        "пирожков",
        "крючков",
        "песков",
        "флажков",
        "кружков",
        "пушков",
        "рычагов",
        "снежков",
        "этажей",
        "очков",
        "осталось денег",
        "еще минут",
        "раз упала",
        "шагов до ворот",
    )
) + (
    "какая цепь",
    "какой свет",
    "какой совет",
    "какие работы",
    "какого цвета вода",
    "как успехи у антона",
    "куда спешишь",
    "куда сейчас смотрю",
    "далеко еще до дома",
    "какие повороты",
)
WORDS = QUESTION + RIVALS
INPUTS = 16 + 2 + len(ALPHABET)


def signature(target, z, logp):
    """Features for a pre-screened top CTC question, never an action."""
    if target not in QUESTION or z.shape != (16,) or not np.isfinite(z).all():
        return None
    y = trim_outer_spaces(logp)
    if y is None:
        return None
    scores = marginal(y, WORDS, ALPHABET)
    if scores is None:
        scores = ctc(y, WORDS)
    best = scores[QUESTION.index(target)]
    if not np.isfinite(best):
        return None
    rivals = scores[len(QUESTION) :]
    gap = np.clip(best - rivals.max(), -30, 30)
    total = np.clip(best - np.logaddexp.reduce(rivals), -30, 30)
    # Use contrast to the most probable letter in each frame, including
    # blank. This component is invariant to additive per-frame shifts.
    letters = np.max(y[:, :-1] - y.max(axis=1, keepdims=True), axis=0)
    return np.concatenate((z, [gap, total], letters.clip(-9, 0))).astype(np.float32)


class QueryHead:
    FIELDS = ("center", "scale", "w", "b", "read", "bias", "threshold", "gap_limit")
    SHAPES = ((INPUTS,), (INPUTS,), (12, INPUTS), (12,), (12,), (1,), (1,), (1,))

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.arrays = tuple(data[k] for k in self.FIELDS)
        if (
            tuple(v.shape for v in self.arrays) != self.SHAPES
            or not all(
                v.dtype == np.float32 and np.isfinite(v).all() for v in self.arrays
            )
            or np.any(self.arrays[1] <= 0)
            or self.arrays[-2][0] < 0
            or not 0 <= self.arrays[-1][0] <= 24
        ):
            raise ValueError("invalid query verifier")

    def score(self, x):
        mu, std, w, b, read, bias, _, _ = self.arrays
        return float(np.tanh(w @ ((x - mu) / std).clip(-4, 4) + b) @ read + bias[0])

    def accept(self, target, z, logp):
        if z[1] < 2 or z[3] > 0.40 or z[0] > self.arrays[-1][0] or z[2] > 5:
            return None
        x = signature(target, z, logp)
        if x is None:
            return None
        value = self.score(x)
        if np.isfinite(value) and value >= self.arrays[-2][0]:
            return value
        return None
