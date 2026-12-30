"""An internal-word duration reference for compressed Russian endings in cl15.

Some final words receive nearly half of their frames on one onset, leaving
little time for a second or third syllable. Estimate a non-final clock from
local letters and stress. If the closing word runs out of room, the reference
and a text-only continuation can relax the model's sentence-final reduction.
All generated audio still comes from the ordinary cl15 sentence and vocoder.
"""

from __future__ import annotations

import re

import numpy as np

from .mel_links import ramp
from .mel_rhythm import alternative

_CLASSES = ("аеёиоуыэюя", "мн", "рл", "птдкбг", "фсзх", "жшцчщ", "ьъ", "в", "й")
KIND = {c: i for i, group in enumerate(_CLASSES) for c in group}
VOWELS = _CLASSES[0]
# bench.voice_final_fit, local context and stressed primary, in log frames.
COEFFICIENTS = np.asarray(
    [
        0.293506,
        0.039710,
        0.177402,
        0.255712,
        0.376662,
        0.384573,
        0.116745,
        0.156914,
        0.273584,
        0.055953,
        0.845812,
        0.800488,
        0.557678,
        -0.057082,
        -0.132882,
        0.111584,
        0.128693,
        -0.142144,
        -0.151142,
        0.631086,
        0.631428,
        0.597911,
        0.642893,
        0.095076,
        0.025660,
        -0.028798,
        0.076866,
        0.183582,
        -0.021713,
        0.000959,
        0.023687,
        -0.010146,
        -0.039729,
        -0.069699,
    ],
    dtype=np.float32,
)


def features(word):
    """One row per letter. Accent marks have no position or duration."""
    plain = word.replace("+", "")
    n = len(plain)
    groups = [KIND[c] for c in plain]
    accent = word.find("+") if "+" in word else word.find("ё")
    if accent < 0:
        raise ValueError("expected one accent")
    indices = np.arange(n)
    g = np.asarray(groups)
    extended = np.r_[-1, g, -1, -1]
    prev = extended[:n]
    nxt = extended[2 : n + 2]
    following = extended[3 : n + 3]
    strong = indices == accent
    first = indices == 0
    last = indices == n - 1
    before = indices == accent - 1
    after = indices > accent
    vowel = g == 0
    broad = np.asarray([c in "аеояё" for c in plain])
    extra = [
        np.full(n, n / 8.0),
        first,
        last,
        strong,
        vowel & before,
        vowel & after,
        vowel & first,
        vowel & last,
        strong & last,
        strong & first,
        prev == 0,
        nxt == 0,
        prev > 0,
        nxt > 0,
        following == 0,
        vowel & ((prev == 0) | (nxt == 0)),
        broad,
        broad & strong,
        before,
        indices == accent + 1,
        after,
        (indices + 0.5) / n,
        [c in "ьюёея" for c in plain],
        [c in "уюоиыэ" for c in plain],
        [c in "зжвгдб" for c in plain],
    ]
    return np.column_stack([g[:, None] == np.arange(len(_CLASSES)), *extra]).astype("f")


def reference(word):
    return np.exp(features(word) @ COEFFICIENTS) - 0.4


# The short lexical correctors already tune these words individually.
_PROTECTED = frozenset(
    {
        "широ",
        "начнем",
        "начнём",
        "искать",
        "открытку",
        "спешки",
        "края",
        "сверю",
        "маяк",
        "ферзь",
        "отчёта",
        "анна",
        "открыла",
        "исправлю",
        "уголок",
        "путь",
        "запись",
        "надпись",
        "ферзя",
        "конь",
        "пешку",
        "ключ",
    }
)
_END = re.compile(r"[а-яё] ([+а-яё]+)[.!]$")


def locate(text, spans, rate, *, compressed=False):
    """Select a long onset followed by a squeezed word ending.

    Normalize time to the user's neutral speed, then require evidence of
    both an extended onset and weak final letters. A separate vowel-to-vowel
    check protects heavily stretched consecutive vowels across the boundary.
    """
    hit = _END.search(text)
    if hit is None:
        return None
    word = hit[1]
    plain = word.replace("+", "")
    n = len(plain)
    if (
        not 4 <= n <= 15
        or word.count("+") + word.count("ё") != 1
        or plain in _PROTECTED
        or sum(ch in VOWELS for ch in plain) < 2
        or len(spans) < n + 5
    ):
        return None
    duration = rate / 1.09
    d = spans[-1 - n : -1]
    ending = d[-2] + d[-1]
    peak = d.max()
    # A 20-frame peak is about 213 ms at normal speed. The original
    # research setting is more intrusive and can shorten inflections
    # which were pronounced correctly on the first pass.
    required = 19.5 if compressed else 16.5
    long = peak >= required * duration and ending <= 8 * duration
    bridge = (
        plain[0] in VOWELS
        and text[hit.start()] in VOWELS
        and spans[-3 - n] >= 18 * duration
        and d[0] >= 11 * duration
    )
    if not (long or bridge):
        return None
    return word


def encode(text, word, style, enc, x):
    """Keep the acoustic phase of an internal word. No extra output tokens."""
    n = len(word.replace("+", ""))
    i = x.shape[1] - 1 - n
    start = i - 4
    idx = np.arange(start, x.shape[1] - 1, dtype="f")
    mask = ramp((idx - i + 4.0) / 5.0)
    strength = 0.83 * mask * (1 - 0.15 * ramp((i + 1 - idx) / 2.0))
    cue, _ = alternative(text[:-1] + " +или уйт+и.", style, enc)
    out = x.copy()
    out[:, start:-1] += strength[None, :, None] * (
        cue[:, start : x.shape[1] - 1] - out[:, start:-1]
    )
    return out


def timing(text, word, spans, rate):
    n = len(word.replace("+", ""))
    start = len(spans) - 1 - n
    scale = rate / 1.09
    target = np.clip(reference(word) * scale * 1.16, 2, 14 * scale)
    out = spans.copy()
    d = 0.28 * spans[start:-1] + 0.72 * target
    out[start:-1] = np.diff(np.rint(np.cumsum(d)), prepend=0)
    out[-1] = round(0.14 * spans[-1] + 0.86 * 8.6 * scale)
    slot = spans[start - 1]
    out[start - 1] = round(0.2 * slot + 0.8 * min(slot, 2 * scale))
    if text.replace("+", "")[start - 2] in VOWELS + "ьй":
        v = spans[start - 2]
        out[start - 2] = round(0.2 * v + 0.8 * min(v, 9 * scale))
    return out
