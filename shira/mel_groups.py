"""Bounded acoustic cues for contrastive Russian letter groups.

All positions refer to the original text after removing the stress marks.
Only an internal text encoding can carry an extra clue. No added letters
or sounds reach the timeline. The single 5-by-13 contour fitted by
bench.voice_groups_fit describes differences of normalized mel envelopes.
"""

from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np

from .mel_dialogue import CENTRES
from .mel_rhythm import alternative

COEFFICIENTS = np.asarray(
    [
        [
            -0.00924,
            0.105027,
            0.174249,
            0.305363,
            0.281102,
            0.171852,
            0.104776,
            -0.051916,
            -0.300509,
            -0.313625,
            -0.336627,
            -0.397654,
            -0.228327,
        ],
        [
            -0.190814,
            -0.271102,
            -0.142721,
            0.353056,
            0.324698,
            0.274503,
            0.442344,
            0.010583,
            -0.329776,
            -0.3726,
            -0.227537,
            -0.292994,
            -0.266344,
        ],
        [
            -0.121245,
            -0.226314,
            -0.149202,
            0.295279,
            0.304792,
            0.244884,
            0.46062,
            -0.075981,
            -0.319356,
            -0.307174,
            -0.186639,
            -0.230588,
            -0.214129,
        ],
        [
            -0.126822,
            -0.195936,
            -0.127002,
            0.141784,
            0.164513,
            0.146523,
            0.310459,
            -0.06872,
            -0.161958,
            -0.113978,
            -0.074032,
            -0.041112,
            -0.070874,
        ],
        [
            -0.073657,
            -0.105384,
            -0.060929,
            0.068422,
            0.047354,
            0.004713,
            0.111581,
            0.020653,
            -0.035588,
            -0.002775,
            -0.025896,
            0.008017,
            -0.041609,
        ],
    ],
    dtype="f",
)
ROW_KNOTS = (4, 9, 12, 16, 20)
BAND_KNOTS = (1, 9, 16, 22, 28, 35, 43, 51, 58, 64, 73, 83, 94)


def basis(knots, n):
    return np.stack(
        [np.interp(np.arange(n), knots, row) for row in np.eye(len(knots))], axis=1
    )


# Compact derivatives are expanded once. Very low frequencies and the
# high noise bands are not used to suggest a vowel.
_CONTRAST = (basis(ROW_KNOTS, 21) @ COEFFICIENTS @ basis(BAND_KNOTS, 100).T).astype("f")
_TAPER = (
    np.clip((CENTRES - 140) / 550, 0, 1) * np.clip((7800 - CENTRES) / 2900, 0, 1)
).astype("f")

# Limit the first experiment to clear morphological matches. In particular
# protect «выиграл», «играю» and the plural «настоящие».
_TERMS = re.compile(r"\b(?:(?:при|пере|ото|разо|по|до|вы)?шлю|выиграю|[а-яё]{2,}щее)\b")
# Only the initial spatial example followed by a likely nominal group
# licenses a small break. «Слева от окна» is a single prepositional group.
_LEAD = re.compile(
    r"^(?:впереди|позади|слева|справа|внизу|сверху) "
    r"(?=[а-яё]{2,}(?:ый|ой|ий|ее|ая|ое|ие|ые|яя)\b)"
)


class Cue(NamedTuple):
    left: int
    right: int
    kind: str


def enabled(mode, delivery):
    """Only the bright performance passed both independent pronunciation checks."""
    return bool(mode) and (
        not delivery or (mode == "expressive" and delivery == "elated")
    )


def locate(plain, hints, *, narrow=False):
    for match in _TERMS.finditer(plain):
        a, b = match.span()
        if match[0].endswith("шлю"):
            yield Cue(b - 3, b, "send")
        elif match[0] == "выиграю":
            if narrow:
                continue
            if hints[a + 1, 2] and not hints[b - 2 : b, 2].any():
                yield Cue(b - 5, b, "win")
        elif plain[b : b + 2] == " и" and not hints[b - 2 : b, 2].any():
            yield Cue(b - 3, b, "singular")
    if narrow:
        return
    mark = _LEAD.match(plain)
    if mark:
        yield Cue(mark.end() - 1, mark.end(), "lead")


def encode(text, cues, style, enc, x):
    """One additional text encoding shared by all matched words."""
    if not any(c.kind in ("send", "win") for c in cues):
        return x
    edits = {}
    plain = text.replace("+", "")
    marked = {
        i - offset
        for offset, i in enumerate(i for i, symbol in enumerate(text) if symbol == "+")
    }
    for cue in cues:
        if cue.kind == "send":
            # Use the more strongly learned consonant transition in «блю».
            # Keep ш in the acoustic path. Only the following two letters
            # receive part of this encoding. Even in «вышлю» the main
            # encoding retains the original primary stress.
            edits[cue.left] = "б"
            if cue.right - 1 not in marked:
                edits[cue.right - 1] = "+ю"
        elif cue.kind == "win":
            edits[cue.right - 2] = "+а"
    second = [
        ("+" if i in marked else "") + edits.get(i, letter)
        for i, letter in enumerate(plain)
    ]
    y, _ = alternative("".join(second), style, enc)
    out = x.copy()
    for cue in cues:
        if cue.kind == "send":
            gain = np.asarray([0.72, 0.47], "f")
        elif cue.kind == "win":
            gain = np.asarray([0.10, 0.34, 0.81, 0.48], "f")
        else:
            continue
        part = slice(cue.right - len(gain), cue.right)
        out[:, part] += gain[None, :, None] * (y[:, part] - out[:, part])
    return out


def timing(plain, cues, spans, rate, *, aligned=False):
    if not cues:
        return spans
    out = spans.copy()
    scale = rate / 1.09
    for a, b, kind in cues:
        if kind == "lead":
            if out[a] < round(6 * scale):
                out[a] = round(8 * scale)
                out[a - 1] = min(out[a - 1], round(14 * scale))
        elif kind == "singular":
            # Pairs of adjacent vowels can coalesce as in «…щее и…».
            out[b] = max(out[b], round(3 * scale))
            out[a - 1] = min(out[a - 1], round(14 * scale))
            out[a:b] = np.rint(np.array([10.0, 7.0, 6.0]) * scale)
        elif aligned:
            # Keep the unchanged suffix on its current frame pair. The
            # acoustic flow consumes two grapheme frames together. Choose
            # the closest parity for the last vowel, preserving the whole
            # word's primary stress and all following phone durations.
            if kind == "win":
                out[b - 3] = min(out[b - 3], round(8 * scale))
                out[b - 2] = max(out[b - 2], round(7 * scale))
                out[b - 1] = max(out[b - 1], round(6 * scale))
            else:
                lower = np.rint(np.asarray([6, 7, 8]) * scale)
                upper = np.rint(np.asarray([9, 8, 12]) * scale)
                out[a:b] = np.clip(out[a:b], lower, upper)
            if (out[a:b].sum() - spans[a:b].sum()) % 2:
                out[b - 1] += 1 if out[b - 1] <= spans[b - 1] else -1
        elif kind == "win":
            out[b - 3 : b] = np.rint(np.array([6.0, 8.0, 7.0]) * scale)
            if b < len(plain) and plain[b] == " ":
                out[b] = max(out[b], round(3 * scale))
        else:
            out[a:b] = np.rint(np.array([8.0, 7.0, 10.0]) * scale)
    return out


def vowel(plain, cues, spans, prior):
    """Apply bounded spectral tilt at a marked terminal pair before flow."""
    result = prior
    for a, b, kind in cues:
        if kind != "singular":
            continue
        d = spans[a:b]
        if d.min() < 2 or d.max() > 24:
            continue
        if result is prior:
            result = prior.copy()
        i = int(spans[:a].sum())
        length = int(d.sum())
        grid = np.interp(
            np.arange(length) + 0.5, np.r_[0, d.cumsum()], [0.0, 7.0, 14.0, 21.0]
        )
        grid = np.clip(grid + 1.5, 0.0, 20.0)
        low = np.minimum(grid.astype(int), 19)
        frac = (grid - low).astype("f")[:, None]
        change = _CONTRAST[low] * (1 - frac) + _CONTRAST[low + 1] * frac
        envelope = np.clip(np.minimum((grid - 1) / 5.0, (21 - grid) / 4.0), 0.0, 1.0)
        delta = change * _TAPER * envelope.astype("f")[:, None] * np.float32(1.95)
        region = result.reshape(-1, 100)[i : i + length]
        old = region * 2 - 2
        moved = old + np.clip(delta, -0.8, 0.8)

        def log_power(spec):
            return np.log(np.exp(np.clip(2 * spec, -40.0, 24.0)).sum(1))

        # Subtracting 1/2 the log-power ratio would exactly conserve frame
        # energy without clipping. Keep 17 percent of the predicted change.
        shift = np.clip(log_power(moved) - log_power(old), -1.15, 1.15)
        moved -= 0.415 * shift[:, None]
        region[:] = (moved + 2) * 0.5
    return result
