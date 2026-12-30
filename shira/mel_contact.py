"""Local acoustic contacts for the frozen cl15 Russian graph.

Offsets refer to the optional-stress-free letter array. Encoder cues never
add a spoken slot. All timing changes happen before sampling, so the caller
retains a single streamed flow and normal cancellation semantics.
"""

from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np

from .mel import letters, stretch
from .mel_coda import Coda, encode, timing
from .mel_dialogue import CENTRES, SIZE

# Keep only consonant contexts with evidence on the independent board.
# «словарик» and «огарок» can lose contrast on the preceding consonant.
# «коврик», «дворик» and stressed -ри́к are different phonetic contexts.
_FINAL = re.compile(r"(?:[дм]арок|[мнх]арик)[.!?]\Z")
_STOP = re.compile(r"\bвокзал(?:а|у|е|ом|ы|ов|ами|ах|ам)?[.!?]\Z")
_HEAD = re.compile(r"^я п[а-яё]+")
_TAP = Coda(
    " от теб+я.",
    (0.0, 0.03, 0.09, 0.33, 0.62, 0.59, 0.55),
    (11, 6, 5, 5, 7),
)
_BANDS = np.array(
    [0, 330, 540, 810, 1150, 1580, 2050, 2580, 3300, 4100, 5500, 7400, 12000]
)
_BASIS = ((CENTRES[:, None] > _BANDS[:-1]) & (CENTRES[:, None] <= _BANDS[1:])).astype(
    "f"
)
_PINCH = np.interp(
    CENTRES,
    [
        150,
        550,
        950,
        1180,
        1370,
        1520,
        1750,
        1950,
        2130,
        2400,
        2790,
        3100,
        3800,
        5000,
        6900,
    ],
    [-1, -2, -4, -4, -2, 1, 4, 6, 6, 4, 1, -2, -2, -2, 0],
)
_RELEASE = np.interp(
    CENTRES,
    [
        140,
        270,
        710,
        980,
        1120,
        1350,
        1500,
        1700,
        1950,
        2200,
        2700,
        3150,
        3950,
        5500,
        7100,
        11300,
    ],
    [-3, -3, -5, -5, -2, 1, 4, 6, 9, 10, 8, 4, 3, 1, -2, -1],
)
_TILT = np.interp(CENTRES, [50, 270, 550, 900, 1200, 1800], [-10, -10, -9, -6, -3, 0])


class Contact(NamedTuple):
    tap: bool = False
    stop: int | None = None
    attack: bool = False

    def features(self, text, controls, enc, x):
        if not self.tap:
            return x
        return encode(text, _TAP, controls, enc, x)

    def clock(self, spans, rate):
        out = timing(spans, _TAP, rate) if self.tap else spans
        if self.attack:
            out = pickup(out, rate)
        if out is not spans and (out.sum() > 2048 or out.min() < 0):
            return spans
        return out

    def spectrum(self, spans, prior):
        if self.stop is None:
            return prior
        return adjust(spans, prior, self.stop, 1.15)


def locate(plain, hints):
    if len(plain) < 9 or len(hints) != len(plain):
        return None
    tap = bool(hints[-5, 2] and not hints[-3, 2] and _FINAL.search(plain))
    stop = _STOP.search(plain)
    attack = bool(_HEAD.match(plain)) and not hints[0, 2]
    if not (tap or stop or attack):
        return None
    return Contact(tap, stop.start() + 2 if stop else None, attack)


def pickup(d, rate):
    """Shorten a potential double «я» while preserving later frame parity."""
    scale = rate / 1.09
    a, b, c = d[:3]
    if a + b < round(16 * scale) or a > round(21 * scale) or c < round(10 * scale):
        return d
    extra = a + b + c
    a, b = round(11 * scale), 1
    c = min(c, round(17 * scale))
    if (a + b + c - extra) % 2:
        c += 1
    if min(a, b, c) < 1:
        return d
    out = d.copy()
    out[:3] = a, b, c
    return out


def landmark(mel, d, i):
    """Locate the closure before /z/ in the predicted spectrum.

    Near a sentence ending a real consonant onset can precede its grapheme
    alignment by more than a tenth of a second. Search for the transition
    from voiced formants through closure to emerging sibilant energy.
    """
    lo = max(0, int(d[: i - 2].sum()) - 3)
    hi = min(len(mel), int(d[: i + 2].sum()) + 3)
    if hi - lo < 8:
        return None
    feat = 10 * np.log10(
        np.maximum(1e-9, np.exp(np.clip(2 * mel[lo:hi], -30, 12)) @ _BASIS)
    )
    middle = feat[:, 2:6].max(axis=1)
    upper = feat[:, 6:9].max(axis=1)
    noise = feat[:, 10:].max(axis=1)
    fricative = np.where(
        (noise > middle + 4)
        & (noise > np.percentile(middle, 90) - 27)
        & (noise > upper + 2)
    )[0]
    if not len(fricative) or fricative[0] < 6:
        return None
    previous = np.maximum.accumulate(middle)
    drop = previous - 0.49 * middle - 0.51 * upper
    centre = int(np.argmax(drop[3 : fricative[0]])) + 3
    if drop[centre] < 11:
        return None
    candidates = np.flatnonzero(middle[:centre] >= previous[centre] - 10)
    if not len(candidates):
        return None
    return lo + int(candidates[-1]), lo + centre


def adjust(spans, prior, i, amount):
    n = int(np.sum(spans))
    if (
        prior.size != (n + 1) // 2 * 200
        or not 2 <= i <= len(spans) - 2
        or n < 12
        or n > 2048
    ):
        return prior
    mel = prior.reshape(-1, 100)[:n] * 2 - 2
    positions = landmark(mel, spans, i)
    if positions is None:
        return prior
    last, centre = positions
    lo, hi = max(0, last - 10), min(n, centre + 11)
    t = np.arange(lo, hi)
    burst = np.exp(-0.5 * ((t - (centre + 1.42)) / 1.22) ** 2)
    vowel = np.exp(-0.5 * ((t - (last - 0.65)) / 1.89) ** 2)
    closure = np.exp(-0.5 * ((t - centre) / 1.43) ** 2)
    delta = (
        burst[:, None] * _RELEASE + vowel[:, None] * _PINCH + closure[:, None] * _TILT
    ) * amount
    out = prior.copy()
    out.reshape(-1, 100)[lo:hi] += np.float32(SIZE * 0.5) * delta.astype("f")
    return out


_MARGIN = 8
_WEIGHTS = np.array([0.94, 0.74, 0.72, 0.21], np.float32)[None, :, None]


def reassign(text, d, prior):
    """The first /t/ may be synthesized as part of the vowel.

    Reallocate a fixed local duration. The original placement of every
    subsequent letter and random noise sample stays exactly the same.
    """

    if (
        not text.startswith("я т")
        or len(text) < 9
        or d.ndim != 1
        or len(d) < 8
        or d.dtype.kind not in "iu"
    ):
        return None
    t = text.replace("+", "")
    if len(d) != len(t) or (d < 0).any() or d.max() > 2048 or d.dtype.itemsize < 2:
        return None
    n = int(d.sum())
    if not 8 < n <= 2048 or prior.shape != (1, (n + 1) // 2, 200):
        return None
    z = d.copy()
    if (
        not t.startswith(("я так ", "я там ", "я так,", "я там,"))
        or not 6 <= d[0] <= 18
        or not 10 <= d[2] <= 23
    ):
        return None
    total = int(d[:4].sum())
    if not 28 <= total <= 55:
        return None
    hi = min(28, total - 7)
    # Limit the decision to the energy peak of voiced middle bands. A natural
    # /t/ already drops the energy ahead of its release. Never add a second one.
    m = prior.reshape(-1, 100)[:hi, 16:52] * 2.0 - 2.0
    y = np.logaddexp.reduce(m * 2.0, axis=1) * 0.5
    drop = (np.maximum.accumulate(y) - y)[8:].max()
    if not np.isfinite(drop) or drop >= 1.52:
        return None
    centre = round(0.48 * total)
    space = round(0.13 * total)
    hold = max(4, min(round(0.23 * total), round(np.sqrt(2.9 * d[2]))))
    z[:4] = [centre, space, hold, total - centre - space - hold]
    return z


def opening(text, spans, x, cond, p, enc, prior, controls, stop):
    """Re-run only the changed prefix in cl15. None denotes cancellation."""
    d = reassign(text, spans, p)
    if d is None:
        return spans, cond, p
    if stop():
        return None
    ids, h = letters("+" + text)
    alt, _ = enc.run(None, {"ids": ids[None], "hints": h[None], "style": controls})
    x = x.copy()
    x[:, :4] += (alt[:, :4] - x[:, :4]) * _WEIGHTS
    if stop():
        return None
    ix, ph = stretch(d)
    if len(ix) % 2:
        ix = np.append(ix, ix[-1])
        ph = np.vstack([ph, ph[-1]])
    # The cl15 prior's local convolutions have pair dilations 1, 2, 4 and 1.
    # It can change at most eight output pairs on the right. Retain one more
    # receptive-field width during this pass to avoid a false boundary.
    last = min((int(d[:4].sum()) + 1) // 2 + _MARGIN, cond.shape[1])
    right = 2 * (last + _MARGIN)
    revised, raw = prior.run(
        None, {"features": x, "indices": ix[None, :right], "phase": ph[None, :right]}
    )
    if stop():
        return None
    c = cond.copy()
    u = p.copy()
    c[:, :last] = revised[:, :last]
    u[:, :last] = raw[:, :last]
    return d, c, u
