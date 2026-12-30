"""Compare ordinary synthesis with a restricted /arVk/ or /vokz/ cue.

Uses frozen cl15 only. The wide ending experiment in voice_anchors hurt
other words. Here stress, word boundary, preceding vowel and consonant
are explicit controls. Tests on shorter words are exploratory and excluded
from the proposed three-syllable correction.
"""

from __future__ import annotations

import argparse
import re
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench import voice_anchors as broad
from bench import voice_groups as audit
from bench.voice_contact_board import SIGNATURE, board
from shira import mel_groups
from shira.mel_rhythm import alternative

MODES = dict.fromkeys(
    ("plain", "clear", "firm", "light"), ("expressive", False, False, "expressive")
)
PAIRS = tuple(("plain", k) for k in list(MODES)[1:])
RIVALS = {
    **dict.fromkeys(("gift", "long", "short", "more"), broad.RIVALS["tap"]),
    **dict.fromkeys(("station", "middle"), broad.RIVALS["kz"]),
}
CONTACT = re.compile(r"\bвокз")
FINAL = re.compile(r"\b([а-яё]+)ар[ои]к[.!?]\Z")
WINDOW = np.array([0, 0.02, 0.07, 0.22, 0.79, 0.71, 0.28], "f")


def locate(plain, hints):
    if len(plain) < 9:
        return None
    if FINAL.search(plain) and hints[-5, 2] and not hints[-3, 2]:
        return mel_groups.Cue(len(plain) - 4, len(plain) - 1, "send")
    hit = CONTACT.search(plain)
    if hit:
        return mel_groups.Cue(hit.start() + 2, hit.end(), "contact")
    return None


def cue_text(text, style, enc, x, mode):
    if mode == "clear":
        return broad.cue_text(text, style, enc, x, False)
    if mode == "firm":
        return broad.cue_text(text, style, enc, x, True)
    weight = WINDOW
    out = x.copy()
    y, _ = alternative(text[:-1] + " от теб+я.", style, enc)
    region = slice(-1 - len(weight), -1)
    out[:, region] += weight[None, :, None] * (y[:, region] - x[:, region])
    return out


def cue_clock(d, rate, mode):
    if mode in ("clear", "firm"):
        return broad.cue_clock(d, rate, mode == "firm")
    out = d.copy()
    out[-4:] = np.rint(np.array([6, 5, 5, 8]) * (rate / 1.09))
    return out


@contextmanager
def experiment(voice, mode):
    previous_locate, previous_encode, previous_timing, previous_vowel = broad.ORIGINAL
    amount = {"clear": 1.15, "firm": 1.55, "light": 1.33}[mode]
    event = None

    def hit(plain, hints, **kw):
        nonlocal event
        base = tuple(previous_locate(plain, hints, **kw))
        event = None
        if base or voice.synth.settings.get("marked"):
            yield from base
            return
        event = locate(plain, hints)
        if event:
            yield event

    def encode(text, cues, style, enc, x):
        if event and event.kind == "send":
            return cue_text(text, style, enc, x, mode)
        return previous_encode(text, cues, style, enc, x)

    def timing(plain, cues, d, rate, **kw):
        if event:
            return cue_clock(d, rate, mode) if event.kind == "send" else d
        return previous_timing(plain, cues, d, rate, **kw)

    def vowel(plain, cues, d, prior):
        if event and event.kind == "contact":
            return broad.adjust(d, prior, event.left, amount)
        return previous_vowel(plain, cues, d, prior)

    with (
        patch.object(mel_groups, "locate", hit),
        patch.object(mel_groups, "encode", encode),
        patch.object(mel_groups, "timing", timing),
        patch.object(mel_groups, "vowel", vowel),
    ):
        yield


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("reports/voice_contact.json"))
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
            fingerprint={"contacts": list(MODES)},
        )


if __name__ == "__main__":
    main()
