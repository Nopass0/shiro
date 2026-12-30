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
from shira.mel_contact import adjust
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
