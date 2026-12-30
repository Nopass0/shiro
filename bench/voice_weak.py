"""Evaluate hidden acoustic cues for intervocalic в and the сч cluster.

Test-only contexts never insert spoken letters or change the stress mask.
All timings are measured before the flow and keep its seeded noise ordering.
"""

from __future__ import annotations

import argparse
import re
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench import voice_groups as audit
from bench.voice_weak_board import SIGNATURE, board
from shira import mel_groups
from shira.mel_rhythm import alternative

MODES = dict.fromkeys(
    ("plain", "beat", "veil", "friction"), ("expressive", False, False, "expressive")
)
PAIRS = (
    ("plain", "beat"),
    ("plain", "veil"),
    ("plain", "friction"),
    ("beat", "veil"),
    ("veil", "friction"),
)
_RIVAL = {
    "advice": (r"сове", ("сое", "сае", "софе", "сафе", "сойе")),
    "counsel": (r"сове", ("сое", "сае", "софе", "сафе", "сойе")),
    "near": (r"ове", ("ое", "ае", "офе", "ойе")),
    "lamp": (r"\bнасчет\b", ("начет", "на что", "начот", "начит")),
}
_TARGET = re.compile(r"\bнасчёт\b|ове(?!щ)")
_TERM = re.compile(r"\bбез с")
_SPEED = 1.09
_CUE = mel_groups.Cue
_ORIGINAL = mel_groups.locate, mel_groups.encode, mel_groups.timing


def located(plain):
    for match in _TARGET.finditer(plain):
        a, b = match.span()
        if match[0] == "насчёт":
            yield _CUE(a, b, "lamp")
        elif a >= 5 and _TERM.fullmatch(plain, a - 5, a):
            yield _CUE(a, b, "twin")
        else:
            yield _CUE(a, b, "lip")


def clocks(plain, events, spans, rate):
    out = spans.copy()
    for a, b, name in events:
        if name == "lamp":
            target = np.asarray([6, 7, 7, 7, 8, 6, 4])
            out[a : b + 1] = np.rint(target[: len(out[a : b + 1])] * rate / 1.08)
        elif name == "twin":
            out[a - 5 : b + 1] = np.rint(
                np.asarray([5, 6, 10, 3, 9, 7, 8, 13, 5])[: len(out[a - 5 : b + 1])]
                * rate
                / 1.124
            )
        else:
            # Offsets from the aligned Russian transition counts.
            target = np.array([6, 8])
            out[a : a + 2] = np.maximum(out[a : a + 2], np.rint(target * rate / _SPEED))
    return out if out.sum() <= 2048 else spans


def encode(text, events, style, enc, x, mode):
    """Use one additional encoding, restoring the source grapheme indices."""
    if mode == "beat" or not events:
        return x
    plain = text.replace("+", "")
    parts = list(plain)
    offsets = np.zeros(len(plain), int)
    for j, part in enumerate(re.findall(r"\+?.", text)):
        if part.startswith("+"):
            parts[j] = part
    for a, b, name in events:
        if name == "lamp":
            parts[a + 2 : a + 4] = ["щ", "щ"]
        else:
            parts[a + 1] += "ф" if mode == "friction" else "в"
            offsets[a + 1] += 1
    alt, _ = alternative("".join(parts), style, enc)
    offset = np.r_[0, offsets.cumsum()]
    out = x.copy()
    for a, b, name in events:
        start = a + 2 if name == "lamp" else max(0, a - 1)
        if name == "lamp":
            gain = np.asarray([0.71, 0.72, 0.36, 0.12, 0.05, 0.10], "f")
        else:
            gain = np.float32(1.1 if mode == "veil" else 0.96) * np.asarray(
                [0.12, 0.14, 0.95], "f"
            )
            if not a:
                gain = gain[1:]
        size = min(len(gain), len(plain) - start)
        source = start + offset[start]
        current = out[:, start : start + size]
        current += gain[None, :size, None] * (alt[:, source : source + size] - current)
    return out


@contextmanager
def experiment(voice, mode):
    if mode not in MODES:
        raise ValueError("invalid weak consonant experiment")
    original_locate, original_encode, original_timing = _ORIGINAL

    def locate(plain, hints, **kwargs):
        previous = tuple(original_locate(plain, hints, **kwargs))
        if previous:
            yield from previous
            return
        for a, b, _ in located(plain):
            # Trigger the same aligned noise remap as other pre-flow clocks.
            yield _CUE(a, b, "send")

    def switch(text, cues, style, enc, x):
        events = tuple(located(text.replace("+", "")))
        if events and all(c.kind == "send" for c in cues):
            return encode(text, events, style, enc, x, mode)
        return original_encode(text, cues, style, enc, x)

    def timing(plain, cues, spans, rate, *, aligned):
        events = tuple(located(plain))
        if events and all(c.kind == "send" for c in cues):
            return clocks(plain, events, spans, rate)
        return original_timing(plain, cues, spans, rate, aligned=aligned)

    with (
        patch.object(mel_groups, "locate", locate),
        patch.object(mel_groups, "encode", switch),
        patch.object(mel_groups, "timing", timing),
    ):
        yield


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("reports/voice_weak.json"))
    a = p.parse_args()
    with patch.dict(audit.RIVALS, _RIVAL):
        audit.run(
            a,
            prompts=list(board()),
            expected=SIGNATURE,
            modes=MODES,
            pairs=PAIRS,
            scope=experiment,
            fingerprint={"weak": list(MODES)},
        )


if __name__ == "__main__":
    main()
