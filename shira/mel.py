"""Russian student speech. CPU-only preprocessing shared by training and runtime."""

from __future__ import annotations

import numpy as np

from shira.pronounce import SYMBOLS, VOWELS


def letters(stress, dur=None):
    """Keep the stress mark on its vowel instead of making an empty phone."""
    text = stress.replace("+", "")
    n = len(text)
    ids = np.empty(n, np.int64)
    hints = np.zeros((n, 12), np.float32)
    j = 0
    for i, c in enumerate(stress):
        if c == "+":
            continue
        strong = c == "ё" or (i and stress[i - 1] == "+")
        ids[j] = SYMBOLS[c] + (40 if strong else 0)
        hints[j, :4] = c.isalpha(), c in VOWELS, bool(strong), c in ".,?!:"
        j += 1
    if not n or not hints[:, 0].any():
        raise ValueError("no Russian letters")
    idx = np.arange(n)
    for k, order in enumerate((slice(None), slice(None, None, -1))):
        h = hints[order]
        edge = np.where(h[:, 0] == 0, idx, -1)
        stop = np.where(h[:, 3] == 1, idx, -1)
        h[:, 4 + k] = np.minimum(idx - np.maximum.accumulate(edge), 10) / 6
        h[:, 6 + k] = np.exp(-(idx - np.maximum.accumulate(stop)) / 7)
    hints[:, 8] = idx / max(n - 1, 1)
    hints[:, 9] = min(n, 100) / 50
    hints[:, 10] = text[-1] == "?"
    hints[:, 11] = text[-1] == "!"
    if dur is None:
        return ids, hints
    d = np.asarray(dur)[[c != "+" for c in stress]]
    if d.sum() != np.sum(dur):
        raise ValueError("spoken stress marker")
    return ids, hints, d


def style_target(mel, hints):
    """Phrase-level low harmonic, spread, log level and phone-rate proxies."""
    bass = mel[:, 5:16]
    voiced = bass.max(1) > 0.5
    if voiced.sum() < 8:
        return np.zeros(4, np.float32)
    peaks = bass.argmax(1)[voiced] + 5
    speed = (len(mel) - min(hints[:, 3].sum() * 11, len(mel) * 0.25)) / max(
        1, hints[:, 0].sum()
    )
    return np.clip(
        np.array(
            [
                (peaks.mean() - 9.4) / 0.7,
                (peaks.std() - 1.7) / 0.4,
                (mel.max(1)[voiced].mean() - 2.52) / 0.24,
                (speed - 7.07) / 0.95,
            ],
            np.float32,
        ),
        -2.5,
        2.5,
    )


def stretch(d):
    """Phone index, centre phase, distance from phone boundaries and duration."""
    d = np.asarray(d, np.int32)
    i = np.repeat(np.arange(len(d)), d)
    right = np.cumsum(d)[i] - np.arange(len(i)) - 0.5
    span = d[i]
    left = span - right
    phase = left / span
    a = np.stack(
        (
            phase,
            1 - phase,
            np.sin(np.pi * phase),
            np.cos(np.pi * phase),
            np.exp(-left / 3),
            np.exp(-right / 3),
            np.log1p(span) - 2,
            0.1 * np.minimum(span, 24),
        ),
        1,
    )
    return i, a.astype(np.float32)


def durations(pred, hints, scale=1.0):
    """Use a rounded cumulative clock to avoid systematic timing drift."""
    raw = np.clip(np.expm1(np.clip(np.asarray(pred).reshape(-1) + 2, 0, 4.2)), 0, 62)
    d = np.clip(raw * scale, np.where(hints[:, 0], 2, 0), 64)
    return np.diff(np.rint(np.cumsum(d)), prepend=0).astype(np.int64)
