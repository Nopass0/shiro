"""Portable evaluation of voiced contacts and unstressed final syllables.

The adjusted /kz/ shares no duration changes with the final-tap experiment.
All candidate overlays use aligned pre-flow features. Source recordings,
recognition logits and speaker embeddings are never consulted for synthesis.
"""

from __future__ import annotations

import argparse
import re
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench import voice_groups as audit
from bench.voice_anchors_board import SIGNATURE, board
from shira import mel_groups as groups
from shira.mel_dialogue import CENTRES, SIZE
from shira.mel_rhythm import alternative

MODES = dict.fromkeys(
    ("plain", "aligned", "extended"), ("expressive", False, False, "expressive")
)
PAIRS = (("plain", "aligned"), ("plain", "extended"), ("aligned", "extended"))
RIVALS = {
    "gift": (r"рок$", ("ок", "лок", "ог", "рк", "ро")),
    "tap": (r"р([ои])к$", (r"\1к", r"л\1к", r"\1г", "рк", r"р\1")),
    "weak": (r"к$", ("", "г", "х", "п", "т")),
    "kz": (r"вокз", ("вабз", "вобз", "ваз", "воз", "вакс")),
    "xfer": (r"кз", ("бз", "з", "кс", "пз", "тз")),
}
MARK = re.compile(r"(?<=[оэю])кз")
ENDING = re.compile(r"[а-яё]р[ои]к[.!?]\Z")
TRANSFER = re.compile(r"[а-яё][ои]к[.!?]\Z")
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
ROOT = np.array([0, 0.08, 0.17, 0.65, 0.90, 0.82, 0.64], "f")
SOFT = np.array([0, 0.03, 0.09, 0.33, 0.62, 0.59, 0.55], "f")
ORIGINAL = groups.locate, groups.encode, groups.timing, groups.vowel


def locate(plain, hints, *, extended):
    """Do not apply a nonsyllabic cue to an explicitly stressed final vowel."""
    if len(plain) < 9:
        return None
    if (
        (ENDING.search(plain) or extended and TRANSFER.search(plain))
        and not hints[-3, 2]
        and hints[max(0, len(plain) - 8) : -3, 2].any()
    ):
        return groups.Cue(len(plain) - 4, len(plain) - 1, "send")
    hit = MARK.search(plain)
    if hit and hit.start() >= 2:
        return groups.Cue(hit.start(), hit.end(), "contact")
    return None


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


def cue_text(text, style, enc, x, strong):
    weight = ROOT if strong else SOFT
    out = x.copy()
    n = out.shape[1]
    y, _ = alternative(text[:-1] + " от теб+я.", style, enc)
    region = slice(n - 1 - len(weight), n - 1)
    out[:, region] += weight[None, :, None] * (y[:, region] - x[:, region])
    return out


def cue_clock(d, rate, strong):
    out = d.copy()
    targets = [13, 6, 6, 6, 8] if strong else [11, 6, 5, 5, 7]
    out[-5:] = np.rint(np.array(targets) * (rate / 1.09))
    return out


@contextmanager
def experiment(voice, mode):
    previous_locate, previous_encode, previous_timing, previous_vowel = ORIGINAL
    extended = mode == "extended"
    event = None

    def hit(plain, hints, **kw):
        nonlocal event
        base = tuple(previous_locate(plain, hints, **kw))
        event = None
        if base or voice.synth.settings.get("marked"):
            yield from base
            return
        event = locate(plain, hints, extended=extended)
        if event:
            yield event

    def encode(text, cues, style, enc, x):
        if event and event.kind == "send":
            return cue_text(text, style, enc, x, extended)
        return previous_encode(text, cues, style, enc, x)

    def timing(plain, cues, d, rate, **kw):
        if event:
            return cue_clock(d, rate, extended) if event.kind == "send" else d
        return previous_timing(plain, cues, d, rate, **kw)

    def vowel(plain, cues, d, prior):
        if event and event.kind == "contact":
            return adjust(d, prior, event.left, 1.55 if extended else 1.15)
        return previous_vowel(plain, cues, d, prior)

    with (
        patch.object(groups, "locate", hit),
        patch.object(groups, "encode", encode),
        patch.object(groups, "timing", timing),
        patch.object(groups, "vowel", vowel),
    ):
        yield


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("reports/voice_anchors.json"))
    a = p.parse_args()
    with patch.dict(audit.RIVALS, RIVALS):
        audit.run(
            a,
            prompts=list(board()),
            expected=SIGNATURE,
            modes=MODES,
            pairs=PAIRS,
            scope=experiment,
            tint=True,
            fingerprint={"anchors": list(MODES)},
        )


if __name__ == "__main__":
    main()
