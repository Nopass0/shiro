"""Estimate unstressed gaps and local pitch resets on independent letter clocks.

A quiet run crossing an *estimated* word edge can start in a stop closure,
so these summaries alone are insufficient evidence for removing any sound.
Every displacement is in source mel frames, every pitch in semitones.
"""

from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np

from shira.mel_boundaries import _ADJECTIVE, _CLAUSE, _GROUP, _JOIN, Gap
from shira.mel_links import F

WORDS = re.compile("[а-яё]+")
VOWELS = "аеёиоуыэюя"
PHONES = (VOWELS, "чцхсшщжзф", "бгд", "пкт", "мнлрй", "в", "ьъ")
EASY = frozenset(
    (
        "и",
        "что",
        "ну",
        "вот",
        "еще",
        "уж",
        "же",
        "да",
        "давай",
        "ли",
        "бы",
        "так",
        "не",
        "там",
    )
)


class WordEdge(NamedTuple):
    words: Gap
    mark: str
    start: int
    stop: int
    before: int
    after: int


def boundaries(text):
    tokens = list(WORDS.finditer(text))
    words = [x[0].replace("ё", "е") for x in tokens]
    for i in range(len(words) - 1):
        a, b = tokens[i].end(), tokens[i + 1].start()
        if text[a:b] not in (" ", ", ", ": ", ". ", "? ", "! "):
            continue
        before = (
            words[i - 1]
            if i and text[tokens[i - 1].end() : tokens[i].start()] == " "
            else ""
        )
        after = (
            words[i + 2]
            if i + 2 < len(words)
            and text[tokens[i + 1].end() : tokens[i + 2].start()] == " "
            else ""
        )
        gap = Gap(words[i], words[i + 1], before, after, a)
        yield WordEdge(gap, text[a], a, b, tokens[i].start(), tokens[i + 1].end())


def quiet_range(power, start, stop, pad=4, cut=-32):
    """Nearest continuous run intersecting a bounded neighbourhood, if any."""
    origin = max(0, start - pad)
    end = min(len(power), stop + pad)
    quiet = power[origin:end] < cut
    spans = np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2) + origin
    if not len(spans):
        return start, start
    size = spans[:, 1] - spans[:, 0]
    distance = np.maximum(0, np.maximum(spans[:, 0] - stop, start - spans[:, 1]))
    j = int(np.argmax(size - 2 * distance))
    if distance[j] > 1:
        return start, start
    return tuple(int(s) for s in spans[j])


def summary(q, energy, a, b):
    n = len(energy)
    left, right = quiet_range(energy, a, b)
    mid = (left + right) // 2 if left < right else (a + b) // 2
    margin_l = max(0, min(mid, a) - 45)
    margin_r = min(n, max(mid, b) + 45)
    before = (
        np.flatnonzero((q[margin_l:mid, 1] > 0.32) & (energy[margin_l:mid] > -20))
        + margin_l
    )
    after = (
        np.flatnonzero((q[mid:margin_r, 1] > 0.32) & (energy[mid:margin_r] > -20)) + mid
    )
    result = np.zeros(13, "f")
    result[:3] = right - left, b - a, float(len(before) >= 6 and len(after) >= 6)
    if result[2] > 0:
        first, second = before[-10:], after[:10]
        lp = float(np.median(q[first, 0])) * F
        rp = float(np.median(q[second, 0])) * F
        le = float(np.median(energy[first]))
        re = float(np.median(energy[second]))
        result[3:] = (
            lp,
            rp,
            le,
            re,
            rp - lp,
            re - le,
            second[0] - first[-1] - 1,
            (q[first[-1], 0] - q[first[0], 0]) * F,
            (q[second[-1], 0] - q[second[0], 0]) * F,
            int(len(first) >= 8 and len(second) >= 8),
        )
    return result


def features(boundary, position, logit, style, text, d, energy, description):
    """Input of gap-conditional regressor includes no reference frame."""
    a, b = boundary.start, boundary.stop
    g = boundary.words
    left, right = g.left, g.right
    origin, edge = int(position[a]), int(position[b])
    n = len(text)
    l0 = origin - position[boundary.before]
    r0 = position[boundary.after] - edge
    len_l, len_r = len(left), len(right)
    core = energy[max(0, origin - 2) : edge + 2]
    mark = boundary.mark
    before = text[:a]
    after = text[b:]
    seg_l = max(before.rfind(c) for c in ".,?!:")
    seg_r = next((j for j, c in enumerate(after) if c in ".,?!:"), len(after))
    loc = np.array(
        [
            (a - seg_l - 1) / 16,
            seg_r / 16,
            a / n,
            1 - a / n,
            n / 70,
            len_l / 5,
            len_r / 5,
            len(g.previous) / 5,
            len(g.following) / 5,
            sum(c in VOWELS for c in left) / 2,
            sum(c in VOWELS for c in right) / 2,
            l0 / 40,
            r0 / 40,
            l0 / max(2, len_l) / 8,
            r0 / max(2, len_r) / 8,
            d[a - 1] / 10,
            d[b] / 10,
            np.mean(core) / 20,
            np.min(core) / 35,
            np.max(core) / 20,
            np.mean(core < -20),
            np.mean(core < -32),
            np.mean(core < -40),
            logit / 2,
            *[mark == j for j in " ,.:!?"],
            *[text[-1] == j for j in ".?!"],
            *[left[-1] in group for group in PHONES],
            *[right[0] in group for group in PHONES],
            left in _JOIN,
            right in _GROUP,
            left in _CLAUSE,
            right in _CLAUSE,
            bool(_ADJECTIVE.fullmatch(left)),
            bool(_ADJECTIVE.fullmatch(right)),
            left in EASY,
            right in EASY,
            *[
                style == j
                for j in (
                    "neutral",
                    "curious",
                    "joy",
                    "calm",
                    "serious",
                    "playful",
                    "annoyed",
                )
            ],
        ],
        "f",
    )
    scales = np.array([15, 15, 1, 4, 4, 10, 10, 5, 5, 25, 3, 3, 1], "f")
    return np.clip(np.concatenate([loc, description / scales]), -3, 3)


def extract(boundaries_model, style, text, body, reference):
    plain = text.replace("+", "")
    d, power, q = body
    rd, rpower, rq = reference
    clock = np.r_[0, np.cumsum(d)]
    old = np.r_[0, np.cumsum(rd)]
    if len(d) != len(rd) or len(d) != len(plain):
        raise ValueError("grapheme clocks differ")
    for gap in boundaries(plain):
        a, b = gap.start, gap.stop
        ref = summary(rq, rpower, int(old[a]), int(old[b]))
        pred = summary(q, power, int(clock[a]), int(clock[b]))
        evidence = boundaries_model.logit(gap.words)
        x = features(gap, clock, evidence, style, plain, d, power, pred)
        yield x, ref, pred, gap, evidence
