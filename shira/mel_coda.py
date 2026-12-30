"""Preserve the final Russian consonant in a short cl15 answer.

The encoder can hallucinate an extra release in «путь» or «надпись» before
a pause. Give its last few vectors a right context, then discard that context
before durations, voicing, flow and waveform synthesis. No audio is appended.
"""

from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np

from .mel_diction import EDGES, WORDS
from .mel_rhythm import alternative
from .pronounce import VOWELS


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

# In these rare forms cl15 can put several frames of the final vowel on
# the onset instead. Keep a right context only in the text encoder, after
# the other lexical corrections. The additional letters never enter flow.
PAWN = Coda(
    " +или уйт+и.",
    tuple(0.90 * w for w in (0.03, 0.12, 0.39, 0.86, 0.97, 0.95, 0.98, 0.99)),
    (4, 12, 7, 6, 6, 7),
)
QUEEN = Coda(
    PAWN.cue,
    tuple(0.90 * w for w in (0.06, 0.20, 0.40, 0.80, 0.90, 0.94, 0.98, 0.99)),
    (7, 6, 6, 7, 13, 7),
)
KEY = Coda(
    " в д+оме.",
    tuple(0.92 * w for w in (0.05, 0.25, 0.55, 0.90, 0.96, 0.95, 0.91)),
    (4, 5, 11, 6, 7),
)
FORMS = {"п+ешку": PAWN, "ферз+я": QUEEN, "ключ": KEY}
FINAL = re.compile(r"\b(п\+ешку|ферз\+я|ключ)([.!,?])$")
HORSE = re.compile(r"\bконь\b")


def prepare(text, *, outgoing):
    """Keep internal words unchanged except the primary vowel in «конь»."""
    text = HORSE.sub("к+онь", text)
    hit = FINAL.search(text)
    if not hit or hit[2] == "," and not outgoing:
        return text, None
    form = FORMS[hit[1]]
    before = text[: hit.start()].replace("+", "")
    if (
        len(before) < 3
        or not before.endswith(" ")
        or not before[-2].isalpha()
        or hit[2] == "?"
        and form is not KEY
    ):
        return text, None
    if form is KEY:
        text = text[: hit.start()] + "кл+юч" + hit[2]
    return text, form


def word_features(text, form, style, enc, x, diction):
    y = encode(text, form, style, enc, x)
    if form is QUEEN:
        # Share the trained stem, never import the soft sign, vowel,
        # or stress of the nominative «ферзь» into «ферзя́».
        start = int(EDGES[WORDS.index("ферзь")])
        stem = slice(start, start + 4)
        target = diction.centre[stem] + diction.delta[stem]
        blend = 0.25 * np.array([0.90, 0.42, 0.88, 0.78], "f")
        y[:, -6:-2] += blend[None, :, None] * (target[None] - y[:, -6:-2])
    return y


def word_timing(text, spans, form, rate):
    scale = rate / 1.09
    out = spans.copy()
    j = len(out) - len(form.frames)
    out[j:] = np.rint(np.array(form.frames) * scale)
    out[j - 1] = min(out[j - 1], round(scale))
    plain = text.replace("+", "")
    if form is KEY:
        out[j - 2] = min(out[j - 2], round(9 * scale))
        if plain[j - 2] == "й":
            out[j - 2] = min(out[j - 2], round(4 * scale))
            out[j - 3] = min(out[j - 3], round(9 * scale))
    elif plain[j - 2] in VOWELS and out[j - 2] > round(15 * scale):
        # A long preceding vowel can repeat the next fricative.
        out[j - 2] = round(10 * scale)
    return out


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
