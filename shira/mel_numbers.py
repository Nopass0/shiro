"""Compact terminal Russian cardinal groups in short cl15 replies.

Condition only the final tens and units in supported positions. In particular
a closure length suitable for /p/ can erase /s/ in «семь». Leave other units,
declensions, lists, explicitly marked stress and longer paragraphs alone.
"""

from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np

from .mel_links import F, project, ramp

TENS = re.compile(
    r"\b(?:двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто)\b"
)
TAIL = re.compile(r" (?:один|пять)[.!]?$")


class Group(NamedTuple):
    first: int
    space: int
    end: int
    onset: bool


def prepare(text):
    """Keep display text, stress and seed. Return offsets in the letter clock."""
    plain = text.replace("+", "")
    hit = TENS.search(plain)
    if (
        not hit
        or not TAIL.fullmatch(plain, hit.end())
        or any(c in plain[: hit.start()] for c in ".!?")
    ):
        return text, None
    # None of the 15 cl15 training examples of «пятьдесят» matched this onset.
    # An unspoken punctuation cue gives the stop a short lead-in.
    onset = hit.start() == 0 and hit[0] == "пятьдесят"
    pad = ", " if onset else ""
    n = len(pad)
    end = hit.end() + 5  # « один» and « пять» have equal length.
    return pad + text, Group(hit.start() + n, hit.end() + n, end + n, onset)


def timing(plain, spans, rate, group):
    """Bound the closing consonant, space and next onset as a single unit."""
    first, space, end, onset = group
    tens = plain[first:space]
    five = plain[space + 1 : end] == "пять"
    out = spans.copy()
    scale = rate / 1.09

    def cap(index, maximum):
        out[index] = min(out[index], round(maximum * scale))

    if tens.endswith("десят"):
        if tens.startswith(("пять", "шесть")):
            cap(space - 4, 8)
            cap(space - 3, 10)
            cap(space - 2, 10)
        cap(space - 1, 5)
    elif tens.endswith("дцать"):
        cap(space - 3, 9)
        cap(space - 2, 6)
        cap(space - 1, 4)
    elif tens.endswith("сто"):
        cap(space - 1, 7)
        cap(space - 2, 6)
    elif tens.endswith("ок"):
        cap(space - 2, 8)
        cap(space - 1, 5)
    cap(space, 1 if five else 2)
    cap(space + 1, 6 if five else 11)
    if onset:
        out[:first] = 0, round(4 * scale)
        out[first : first + 5] = np.rint(np.array([5, 6, 5, 4, 4]) * scale)
    elif first and plain[first - 1] == " ":
        cap(first - 1, 5)
    return out


def control(q, spans, group):
    """Partially match the previous voiced second, leaving a natural fall."""
    t = np.arange(len(q), dtype="f")
    positions = np.r_[0, np.cumsum(spans)] * 0.5
    start, middle, finish = positions[[group.first, group.space, group.end]]
    pitch, voice, energy = F * q[:, 0], q[:, 1], q[:, 2]
    w = np.clip((voice + 0.16) / 0.91, 0, 1) * np.clip((energy + 0.52) / 0.89, 0, 1)
    use = (w > 0.5) & (t >= start - 4) & (t <= finish)
    if use.sum() < 6:
        return None
    left = (w > 0.5) & (t >= start - 55) & (t <= start - 5)
    if left.sum() < 6:
        left = use
    note, peak = np.median(pitch[use]), np.median(pitch[left])
    volume, source = np.median(energy[use]), np.median(energy[left])
    amount = np.clip((peak - note - 0.8) * 0.45 + (-1.5 - note) * 0.20, -0.9, 2.6)
    gain = np.clip((source - volume) * 13.57 * 0.78 + 1.0, 0.0, 3.25)
    edge = ramp((t - start + 9) / 11) * ramp((finish + 2 - t) / 6)
    shift = (amount * edge).astype("f")
    # Keep the two stressed syllables distinct over the shortened closure.
    shift += 0.38 * np.exp(-0.5 * ((t - middle + 4) / 7.5) ** 2)
    level = (gain * edge).astype("f") * np.clip(energy + 1.15, 0, 1)
    return shift * w, level


def apply(dialogue, group, spans, cond, prior):
    q = dialogue.estimate(cond)
    correction = control(q, spans, group)
    if correction is None:
        return cond, prior
    shift, level = correction
    return project(dialogue, q, shift, level, cond, prior, limit=1.35)
