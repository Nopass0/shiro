"""Experimental breath groups derived from cl15 direct speech.

Focus on ordinary punctuation and relative voiced register. There is no
lexical replacement, alternate sentence embedding, or recorded speech.
Use only explicit internal punctuation. Never extend an unmarked end.
"""

from __future__ import annotations

import numpy as np

from shira.mel_cadence import confidence
from shira.mel_dialogue import SIZE
from shira.mel_links import F, curve, project, ramp
from shira.mel_questions import QUERY
from shira.mel_turn import ENDING

REFERENCE = (370, 455, 533)
GAIN_DB = -5.85


def short_questions(t, h, d, tick, w):
    """A weak rise near the stressed vowel of a compact yes/no question."""
    edge = np.r_[0, np.cumsum(d)]
    start = 0
    for m in ENDING.finditer(t):
        j = m.start()
        a = start
        start = j + 2
        words = t[a:j]
        if (
            m[0] != "?"
            or not words
            or len(words) > 22
            or len(words.split()) > 3
            or QUERY.search(words)
        ):
            continue
        first = a + max(words.rfind(","), words.rfind(" ")) + 1
        vowels = np.flatnonzero(h[first:j, 1]) + first
        if not len(vowels):
            continue
        strong = np.flatnonzero(h[first:j, 2]) + first
        accent = strong[-1] if len(strong) else vowels[-1]
        expected = edge[accent] + 0.5 * d[accent] - 4
        clip = (tick >= edge[first] - 2) & (tick < edge[j] + 4)
        overlap = w * np.exp(-0.5 * ((tick - expected) / 10) ** 2) * clip
        if overlap.sum() < 0.50:
            continue
        centre = (tick @ overlap) / overlap.sum()
        offset = tick - centre
        rise = 1.8 * np.exp(-0.5 * ((offset - 2) / 6) ** 2) - 0.87 * np.exp(
            -0.5 * ((offset + 8) / 5) ** 2
        )
        yield clip * w * rise


def adjust(dlg, t, h, d, c, z, selected, *, strength=1.0):
    """Pitch and level in cl15's harmonic response space, for voiced rows only."""
    if not selected or len(t) != len(d) or c.shape[1] < 6:
        return c, z
    q = dlg.estimate(c)
    w = confidence(q)
    tick = np.arange(len(q)) * 2 + 1
    voice = w > 0.57
    if voice.sum() < 5:
        return c, z
    pitch = curve(q[:, 0] * F, w, 3)
    ref = np.median(pitch[voice])
    # Centre the median near 230 Hz while preserving the speaker register.
    # Prevent an already low note from being pressed further down.
    offset = np.clip(0.66 * (-1.1 - ref), -1.25, 0.7)
    move = w * (offset + np.clip(0.11 * (pitch - ref), -0.69, 0.50))
    gain = np.zeros(len(w), "f")
    for rise in short_questions(t, h, d, tick, w):
        move += rise
        gain += np.maximum(0.52 * rise, 0)
    move = np.clip(
        move, np.minimum(-0.05, -6.9 - pitch), np.maximum(0.05, 5.34 - pitch)
    )
    c, z = project(dlg, q, move * strength, gain * strength, c, z, limit=1.5)
    # The extension after a hard stop can produce a faint extra aspiration.
    # Soften only the quiet suffix in that added pause. Never attenuate a
    # phrase after a comma, the next initial hiss, or any active consonant.
    tail = selected[-1]
    if tail.final and d[-1] >= 24:
        flat = z.reshape(-1, 100)
        size = int(d[-1])
        start = int(d.sum()) - size
        p = flat[start : start + size]
        power = 10 * np.log10(np.exp(np.clip(p * 4, -40, 24)).sum(1))
        quiet = ramp((2.0 - power) / 8)
        gate = ramp((np.arange(size) - 9) / 7) * quiet
        p -= np.float32(0.5 * SIZE * 18) * gate[:, None]
    return c, z
