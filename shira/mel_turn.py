"""Inter-sentence timing for connected cl15 speech.

Timing comes from punctuation and its whitespace. The live pause extender
never changes the denoiser or vocoder timeline. The time scale is documented in
reports/voice_turn_fit.json. No previous request or generated audio is kept.
"""

from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np

from .mel_emphasis import SOURCE
from .vocos import HOP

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


class Rest(NamedTuple):
    frame: int
    frames: int


def plan(t, spans, selected, rate, prior):
    """Look for a quiet centre at a compressed sentence boundary.

    Each centre is a single 256-sample frame wholly inside one PCM block,
    regardless of the dynamic voice scheduling policy. A quiet prior only
    nominates a frame. The actual output must independently pass the gate.
    """
    requested = on_clock(t, spans, selected, rate)
    if requested is spans:
        return ()
    edge = np.r_[0, np.cumsum(spans)]
    n = int(edge[-1])
    if n < 16 or n > 2048 or prior.size != ((n + 1) // 2) * 200:
        return ()
    flat = prior.reshape(-1, 100)[:n]
    level = 10 * np.log10(np.exp(np.clip(flat * 4, -42, 32)).sum(axis=1))
    level -= np.percentile(level, 90)
    additions = []
    for r in selected:
        j = r.right
        a = int(edge[j])
        b = int(edge[j + 1 if r.final else j + 2])
        extra = int((requested[j : j + 2] - spans[j : j + 2]).sum())
        if extra < 3 or a < 6 or b - a > 32:
            continue
        lo = max(2, a - 2)
        hi = min(n - 2, b + 2)
        quiet = level[lo:hi] < -34
        edges = np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2)
        # A stop can have a long silent closure followed by a quiet release
        # mapped to the punctuation. Never hold that closure. Look for a
        # later valley and abstain if it cannot be distinguished.
        word = t[r.left : j].rstrip("ь")
        stop = word.endswith(tuple("бгдкптцч"))
        earliest = a + max(2, int(np.ceil((b - a) * (0.50 if stop else 0.20))))
        candidates = []
        for left, right in edges:
            mid = max(earliest, int(lo + (left + right - 1) // 2))
            if right - left >= 4 and mid + 1 < lo + right and level[mid] <= -36:
                candidates.append((right - left, mid))
        if candidates:
            _, mid = max(candidates)
            if not additions or mid > additions[-1].frame:
                additions.append(Rest(mid, min(extra, 18)))
    return tuple(additions)


_FADE = np.cos(np.linspace(0, np.pi / 2, 96)) ** 2


def extend(pcm, first, rests):
    """Extend verified near-silence after quantisation, in the current block.

    A 4 ms cosine-squared taper on either side of a low-amplitude crossing
    prevents a DC step. All distant samples retain the original int16 values.
    """
    if not rests:
        return pcm
    out = None
    offset = 0
    for rest in rests:
        start = rest.frame * HOP - first
        if start < 0 or start + HOP > len(pcm):
            continue
        frame = pcm[start : start + HOP].astype(np.float64)
        # Check both mean square level and peaks. A single burst can be
        # quiet on average and still carry an audible consonant release.
        if frame @ frame > HOP * (0.003 * 32768) ** 2 or np.max(np.abs(frame)) > 320:
            continue
        mid = start + 104 + int(np.argmin(np.abs(frame[104:152])))
        if out is None:
            out = []
        width = len(_FADE)
        out.extend(
            (
                pcm[offset : mid - width],
                np.rint(pcm[mid - width : mid] * _FADE).astype(pcm.dtype),
                np.zeros(rest.frames * HOP, dtype=pcm.dtype),
                np.rint(pcm[mid : mid + width] * _FADE[::-1]).astype(pcm.dtype),
            )
        )
        offset = mid + width
    if out is None:
        return pcm
    out.append(pcm[offset:])
    return np.concatenate(out)
