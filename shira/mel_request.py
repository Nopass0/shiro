"""Shorten silent gaps between an initial Russian modal verb and a following infinitive.

A long predicted space can hide a fricative or a stop closure. Only shorten
the middle of a contiguous, exceptionally quiet run in its own space.
The original letter timing, noise and denoising process stay the same.
"""

from __future__ import annotations

import re

import numpy as np

from .mel_boundaries import gaps
from .mel_emphasis import SOURCE
from .mel_final import VOWELS

INITIAL = frozenset(("можешь", "хочешь", "будешь", "сможешь", "умеешь"))
VERB = re.compile(r"[а-я]{2,20}(?:ть(?:ся)?|ти(?:сь)?|чь(?:ся)?)$")


def first(text):
    """An ordinary space only, without intervening punctuation or previous turn."""
    if text.partition(" ")[0] not in INITIAL:
        return None
    gap = next(gaps(text), None)
    if (
        gap is None
        or gap.offset != len(gap.left)
        or gap.left not in INITIAL
        or not VERB.fullmatch(gap.right)
        or gap.right[0] in VOWELS
    ):
        return None
    return gap


def middle(power, lower, upper, reserve):
    run = power[lower:upper] < -38.0
    edges = np.flatnonzero(np.diff(np.r_[False, run, False])).reshape(-1, 2)
    if not len(edges):
        return None
    low, high = edges[np.argmax(edges[:, 1] - edges[:, 0])]
    frames = int(high - low)
    drop = min(7, frames - max(4, reserve))
    if drop < 2:
        return None
    start = int(lower + low + (frames - drop) // 2)
    return start, start + drop


def choose(text, spans, prior, model, rate, hold):
    gap = first(text)
    if (
        gap is None
        or model is None
        or model.source != SOURCE
        or len(text) != len(spans)
    ):
        return None
    width = int(spans[gap.offset])
    if not 7 <= width <= 32 or model.logit(gap) > -1.5:
        return None
    n = int(spans.sum())
    a = int(spans[: gap.offset].sum())
    if a < 23 or a + width >= n - 26 or not 0.87 <= rate <= 1.32:
        return None
    z = prior.reshape(-1, 100)[:n]
    spectrum = np.exp(np.clip(z * 4, -40, 24))
    broad = 10 * np.log10(spectrum.sum(1))
    broad -= np.percentile(broad, 90)
    reserve = round(hold * rate / 1.09)
    return middle(broad, a, a + width, reserve)


def output(n, cuts):
    if cuts is None:
        return None
    left, right = cuts
    if not 0 < left < right < n - 1:
        raise ValueError("invalid quiet run")
    return np.concatenate((np.arange(left), np.arange(right, n)))
