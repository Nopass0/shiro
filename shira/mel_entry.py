"""Internal spectral onset and repeated-В controls for the calibrated cl15 voice.

The onset predictor uses five normalized points of a voiced trajectory.
It is a median fit over the training split in bench.voice_entry_fit.
The text, original durations of untouched letters, and all PCM are preserved
until the regular acoustic solver runs. There are no waveform templates.
"""

from __future__ import annotations

import re

import numpy as np

from .mel_dialogue import CENTRES
from .mel_groups import Cue
from .mel_rhythm import alternative

# fmt: off
BANDS = np.asarray([
    130,205,265,355,445,540,655,780,920,1150,1350,1550,1760,
    2000,2220,2490,2790,3100,3430,3800,4300,4970,5480,6430,7710,9430,
],dtype="f")
TEMPLATE = np.asarray([
    [-4759, -2610, -1351, -2101, -2518, -3192, -4056, -4415, -4402, -4694, -5009, -5068, -5140, -4858, -4406, -3109, -2282, -2442, -2935, -3466, -3043, -3908, -5183, -5291, -4286, -4366],
    [-5290, -3348, -1523, -2716, -3267, -3631, -4337, -4674, -4614, -4820, -5105, -5066, -5070, -4873, -4323, -3157, -2426, -2565, -2883, -3462, -3274, -3990, -5058, -5001, -4048, -4293],
    [-5559, -3338, -1649, -3025, -3586, -3975, -4640, -4764, -4769, -4951, -5262, -5144, -5164, -4972, -4674, -3519, -2855, -2954, -3309, -4045, -3722, -4216, -4822, -4781, -3998, -4234],
    [-5466, -3014, -1628, -3165, -3437, -3987, -4550, -4842, -4796, -5016, -5263, -5103, -5112, -5038, -4638, -3767, -3367, -3578, -4163, -4503, -4074, -4274, -4666, -4514, -4098, -4380],
    [-4969, -2255, -1625, -3232, -3432, -4182, -4609, -4894, -4790, -4892, -5083, -5145, -5062, -5134, -4799, -4162, -3885, -4068, -4511, -4985, -4762, -4891, -5195, -4826, -4540, -4921],
],dtype="f") * np.float32(.001)
# fmt: on

_REPEATED = re.compile(r"\bв в(?=осемь\b)")
_HOUR = re.compile(r"\bв в(?=осемь[.!?]\Z)")
_BINS = np.interp(CENTRES, BANDS, np.arange(len(BANDS)))
_BANDS = np.maximum(0.0, 1 - abs(_BINS[:, None] - np.arange(len(BANDS)))).astype("f")
_BANDS /= _BANDS.sum(axis=0)
_INDEX = np.minimum(_BINS.astype("i4"), len(BANDS) - 2)
_FRAC = (_BINS - _INDEX).astype("f")
_FOCUS = np.interp(
    BANDS,
    [125, 225, 365, 520, 760, 1530, 2060, 2540, 3020, 4100, 5150],
    [0, 0, 0.63, 1.0, 0.9, 0.86, 1.0, 0.97, 0.75, 0.28, 0],
).astype("f")
_LOW = (CENTRES > 140) & (CENTRES < 535)
_HIGH = CENTRES > 4120


def _bump(hz, ratio):
    return np.exp(-0.5 * (np.log(CENTRES / hz) / np.log(ratio)) ** 2).astype("f")


_CONTRAST = 0.6 * _bump(2680, 1.14) - 0.6 * _bump(1900, 1.18) - 0.95 * _bump(506, 1.24)


def locate(plain, hints, *, narrow=False):
    # An explicit user accent is bypassed earlier. Also protect lexical
    # primary stress predicted by the front end, e.g. «и́споведь».
    if plain.startswith("испр" if narrow else "исп") and not hints[0, 2]:
        yield Cue(0, 3, "initial")
    if narrow:
        return
    for match in _REPEATED.finditer(plain):
        yield Cue(match.start(), match.end(), "clock")


def final_hour(plain, *, isolated=False):
    """The last preposition only. Avoid extending «в восемь утра»."""
    match = _HOUR.search(plain)
    if isolated and match:
        prefix = plain[: match.start()].rstrip()
        if prefix and prefix[-1] not in ",.!?":
            return ()
    return (Cue(*match.span(), "clock"),) if match else ()


def encode(text, cues, style, enc, x):
    # One auxiliary pass for the phrase. A doubled letter models the
    # release from silence; an internal comma models a weak closure between
    # repeated consonants. The auxiliary durations are never consumed.
    first = cues[0].kind == "initial"

    def insert(m):
        at = len(text[: m.start()].replace("+", ""))
        return "в, в" if any(c.left == at and c.kind == "clock" for c in cues) else m[0]

    alt = re.sub(r"\bв в(?=\+?осемь\b)", insert, text)
    if first:
        alt = "и+" + alt
    mapping = alt.replace("+", "")
    positions = [m.start() for m in re.finditer(r"\bв, в(?=осемь\b)", mapping)]
    twins = sum(c.kind == "clock" for c in cues)
    if len(positions) != twins or len(mapping) != x.shape[1] + first + twins:
        return x
    y, _ = alternative(alt, style, enc)
    out = x.copy()
    if first:
        out[:, 0] += 0.77 * (y[:, 1] - out[:, 0])
        out[:, 1] += (0.19 * 0.77) * (y[:, 2] - out[:, 1])
    weight = np.asarray([0.65, 0.81, 0.14], "f")[None, :, None]
    for (a, b, _), index in zip(
        (c for c in cues if c.kind == "clock"), positions, strict=True
    ):
        section = out[:, a:b]
        section += weight * (y[:, [index, index + 2, index + 3]] - section)
    return out


def clock(spans, cues, rate):
    out = spans.copy()
    for a, b, kind in cues:
        target = (12, 8, 10) if kind == "initial" else (9, 5, 8)
        out[a:b] = np.rint(np.asarray(target) * (rate / 1.09))
    return out if out.sum() <= 2048 else spans


def _logpower(m):
    return np.log(np.exp(np.clip(2 * m, -40, 24)).sum(axis=-1, keepdims=True))


def normalized(m):
    return m @ _BANDS - 0.5 * _logpower(m)


def initial(m, limit):
    """Formant correction on active frames only. No time-scale modification."""
    if limit < 9 or limit > min(len(m), 60):
        return m
    low = m[:limit, _LOW].max(1)
    noise = m[:limit, _HIGH].max(1)
    peak = low.max()
    strong = (low > max(-1.1, peak - 2.4)) & (low > noise - 0.4)
    if not np.any(strong):
        return m
    start = int(np.argmax(strong))
    stop = next(
        (
            i
            for i in range(start + 3, limit)
            if low[i] < peak - 2.75 or low[i] < noise[i] - 0.35
        ),
        limit - 1,
    )
    if not 3 < stop - start < 22 or stop >= limit - 1:
        return m
    pos = np.arange(len(m), dtype="f")
    index = np.clip((pos - start + 0.25) * 5 / (stop - start) - 0.5, 0.0, 4.0)
    left = np.minimum(index.astype("i4"), 3)
    fraction = (index - left).astype("f")[:, None]
    target = TEMPLATE[left] + fraction * (TEMPLATE[left + 1] - TEMPLATE[left])
    error = 0.89 * (target - normalized(m)) * _FOCUS
    shift = error[:, _INDEX] + _FRAC * (error[:, _INDEX + 1] - error[:, _INDEX])
    weight = np.interp(
        pos, [start - 1, start + 1.5, stop - 1.5, stop + 2], [0.0, 0.86, 1.0, 0.0]
    ).astype("f")
    delta = np.clip(weight[:, None] * (shift + 1.12 * _CONTRAST), -4.7, 3.4)
    new = m + delta
    # Keep 98% of the frame-wise normalization. Limit amplification of a
    # weak segment. A zero weight leaves both spectrum and energy unchanged.
    new -= 0.49 * np.clip(_logpower(new) - _logpower(m), -8.0, 8.0)
    return new


def adjust(spans, cues, prior):
    """Before flow, shape a short vowel and a repeated consonant closure."""
    out = prior.copy()
    frames = out.reshape(-1, 100)
    for a, b, kind in cues:
        if kind == "initial":
            limit = int(spans[:b].sum())
            head = frames[: limit + 3]
            result = initial(head * 2 - 2, limit)
            head[:] = (result + 2) * 0.5
        else:
            # Preserve the same articulation on each В with a gentle
            # energy trough in the otherwise missing sound boundary.
            start = int(spans[:a].sum())
            width, gap, last = map(int, spans[a:b])
            if min(width, last) < 5 or gap < 3 or max(width, last, gap) > 18:
                continue
            end = width + gap + last
            axis = [
                0,
                2,
                width - 2,
                width + 1,
                width + gap - 1,
                width + gap + 2,
                end - 2,
                end,
            ]
            db = np.interp(
                np.arange(end) + 0.5, axis, [0, 4.5, 4.5, -12, -12, 1.1, 1.1, 0]
            )
            frames[start : start + end] += db.astype("f")[:, None] / 17.372
    return out
