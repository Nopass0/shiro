"""Inter-sentence timing for connected cl15 speech.

Only the relative lengths of punctuation and its whitespace are adjusted,
before the acoustic prior. The source of the time scale is documented in
reports/voice_turn_fit.json. No previous request or generated audio is kept.
"""

from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np

from .mel_emphasis import SOURCE

BREAK = re.compile(r"[.!?](?= [а-яё])")
ENDING = re.compile(r"[.!?]")


class Region(NamedTuple):
    left: int
    right: int
    short: bool
    question: bool
    final: bool


def regions(t, *, following=False):
    """Only acoustic sentence joins, not a connective, comma or a new packet."""
    start = 0
    for m in ENDING.finditer(t):
        j = m.start()
        a = start
        start = j + 2
        if j <= a or not t[j - 1].isalpha():
            continue
        final = j + 1 == len(t)
        if final and not following:
            continue
        if not final and BREAK.match(t, j) is None:
            continue
        yield Region(a, j, len(t[a:j].split()) <= 2, t[j] == "?", final)


def on_clock(t, d, selected, rate, *, question_base=34):
    """Restore a pause towards 370–455 ms, preserving the left/right split.

    Forty-three cl15 frames at the default rate approximate 455 ms. Blend
    with the predicted clock to leave smaller openings and varied phrasing.
    """
    if not selected or len(t) != len(d) or not 0.87 <= rate <= 1.33:
        return d
    factor = (rate / 1.09) ** 0.65
    x = d.copy()
    for r in selected:
        j = r.right
        if r.final:
            # The next independent window will supply its own entry silence.
            x[j] = max(x[j], round(29 * factor))
            continue
        a, b = x[j : j + 2]
        if a + b > 52 * factor:
            continue
        # The prior already holds a question for about 31 frames, versus
        # 16 for a full stop. At those medians aim for 39 and 35 frames.
        base = question_base if r.question else 38 if t[j] == "!" else 35
        target = round(base * factor + 0.34 * (a + b - 16 * factor))
        count = int(max(a + b, min(51 * factor, target)))
        if count <= a + b:
            continue
        # Assign the extra frames to punctuation and space, never a phone.
        left = round(count * (a / (a + b) if a + b >= 4 else 0.64))
        x[j : j + 2] = left, count - left
    n = int(x.sum())
    if n >= 2048 or np.array_equal(x, d):
        return d
    # Preserve the pairing of mel frames for the next acoustic block.
    if (n - int(d.sum())) % 2:
        x[int(np.flatnonzero(x != d)[0])] += 1
    return x


def eligible(cfg):
    return (
        cfg.get("tint") is not None
        and cfg.get("connected")
        and cfg.get("clusters") is not None
        and cfg["clusters"].source == SOURCE
        and not any(
            cfg.get(k)
            for k in (
                "explicit",
                "marked",
                "pacing",
                "final_clock",
                "cadence",
                "cue",
                "packet",
                "breaths",
            )
        )
    )
