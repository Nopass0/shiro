"""Preserve the final Russian consonant in a short cl15 answer.

The encoder can hallucinate an extra release in «путь» or «надпись» before
a pause. Give its last few vectors a right context, then discard that context
before durations, voicing, flow and waveform synthesis. No audio is appended.
"""

from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np

from .mel_rhythm import alternative


class Coda(NamedTuple):
    # Position is measured backwards on the unstressed letter clock.
    cue: str
    weights: tuple[float, ...]
    frames: tuple[int, ...]


PATH = Coda(
    " к в+ыходу.", (0.0, 0.1, 0.45, 0.85, 0.89, 0.88, 0.88), (10, 0, 5, 6, 4, 3, 7)
)
LABEL = Coda(
    " на экр+ане.",
    tuple(0.82 * w for w in (0.0, 0.03, 0.12, 0.29, 0.55, 0.93, 0.97, 0.96, 0.93)),
    (8, 11, 5, 7, 7, 7, 4, 7),
)
RECORD = Coda(LABEL.cue, LABEL.weights[1:], (10, 10, 7, 7, 7, 4, 7))
TARGET = re.compile(r"\b(путь|н\+адпись|з\+апись)([.!,])$")


def locate(text, *, outgoing):
    hit = TARGET.search(text)
    if not hit or hit.start() < 3 or hit[2] == "," and not outgoing:
        return None
    if text[hit.start() - 1] != " " or not text[hit.start() - 2].isalpha():
        return None
    if hit[1] == "путь":
        # Only the glide + stop transition. Applying it after a vowel
        # produces a duplicated /p/ in «вот это путь».
        if hit[2] != "," and text[hit.start() - 3 : hit.start() - 1] in {
            "ий",
            "ой",
            "ый",
        }:
            return PATH
        return None
    return LABEL if hit[1] == "н+адпись" else RECORD


def encode(text, coda, style, enc, x):
    right, _ = alternative(text[:-1] + coda.cue, style, enc)
    part = slice(x.shape[1] - 1 - len(coda.weights), x.shape[1] - 1)
    y = x.copy()
    blend = np.array(coda.weights, "f")[None, :, None]
    y[:, part] += blend * (right[:, part] - y[:, part])
    return y


def timing(spans, coda, rate):
    out = spans.copy()
    scale = rate / 1.09
    if coda is PATH:
        # A long glide followed by a pause and a long [p] can trigger a
        # second closure in «обратный путь». Keep the vowel and glide in
        # proportion. There is no independent pause before the stop.
        out[-7:] = np.rint(np.array(coda.frames) * min(scale, 1.0))
        out[-8] = min(out[-8], round(7 * scale))
        out[-7] = max(round(6 * scale), min(spans[-7], round(11 * scale)))
    else:
        out[-len(coda.frames) :] = np.rint(np.array(coda.frames) * scale)
    return out
