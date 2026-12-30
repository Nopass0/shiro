"""Independent final-hour and intense-expression comparisons on frozen cl15."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench.voice_endings import signature
from bench.voice_final_hour_board import SIGNATURE, board
from bench.voice_groups import run
from shira import mel_entry, mel_groups

MODES = {
    "plain": ("clear", False, False, "narrow"),
    "aligned": ("strong", False, False, "hour"),
    "extended": ("strong", False, False, "extended"),
}


ORIGINAL_ENCODE = mel_entry.encode


def last_syllable(spans, cue, rate, extended=False):
    """Make room for a final reduced vowel and its nasal release."""
    a = cue.right
    part = spans[a : a + 5]
    target = (16, 6, 7, 7, 2) if extended else (15, 7, 7, 7, 2)
    d = np.rint(np.array(target) * rate / 1.09)
    if len(part) != 5 or not 0 < part[0] < 32:
        return spans
    result = spans.copy()
    result[a] = min(part[0], d[0])
    result[a + 1 : a + 5] = np.maximum(part[1:], d[1:])
    return result if result.sum() <= 2048 else spans


def extended(text, cue, style, enc, x):
    """Optional auxiliary continuation. Only the final four embeddings mix."""
    out = ORIGINAL_ENCODE(text, (cue,), style, enc, x)
    a = cue.right + 1
    if a + 5 != out.shape[1]:
        return out
    extra, _ = mel_entry.alternative(text[:-1] + " а.", style, enc)
    gain = np.array([0.15, 0.53, 0.68, 0.38], "f")[None, :, None]
    out = out.copy()
    out[:, a : a + 4] += gain * (extra[:, a : a + 4] - out[:, a : a + 4])
    return out


def level(spans, cue, prior):
    """A bounded boost (<2.5 dB) after the sibilant, before acoustic flow."""
    a = cue.right + 1
    start = int(spans[: a + 1].sum())
    mid = int(spans[: a + 2].sum())
    end = int(spans[: a + 4].sum())
    if start >= mid or end - mid < 3:
        return prior
    out = prior.copy()
    db = np.interp(
        np.arange(start, end), [start, mid, end - 2, end + 1], [0, 2.25, 2.5, 0]
    )
    out.reshape(-1, 100)[start:end] += db.astype("f")[:, None] / 17.372
    return out


@contextmanager
def experimental_clock(voice, mode):
    """Replay rejected duration extensions without a client-side code path."""
    if mode not in ("aligned", "extended"):
        raise ValueError("unexpected hour experiment")
    keep = voice.entry, voice.groups
    voice.entry = voice.groups = "expressive"
    original_clock = mel_entry.clock
    original_adjust = mel_entry.adjust
    original_hour = mel_entry.final_hour

    def identify(plain, **_):
        return original_hour(plain, isolated=False)

    def clock(spans, cues, rate):
        d = original_clock(spans, cues, rate)
        return last_syllable(d, cues[0], rate, mode == "extended")

    def encode(text, cues, style, enc, x):
        if mode == "extended":
            return extended(text, cues[0], style, enc, x)
        return ORIGINAL_ENCODE(text, cues, style, enc, x)

    def adjust(spans, cues, prior):
        p = original_adjust(spans, cues, prior)
        clock_cues = [cue for cue in cues if cue.kind == "clock"]
        if mode == "extended" and clock_cues:
            return level(spans, clock_cues[0], p)
        return p

    try:
        with (
            patch.object(mel_groups, "enabled", lambda *_: True),
            patch.object(mel_entry, "final_hour", identify),
            patch.object(mel_entry, "clock", clock),
            patch.object(mel_entry, "encode", encode),
            patch.object(mel_entry, "adjust", adjust),
        ):
            yield
    finally:
        voice.entry, voice.groups = keep


def conditions(delivery):
    items = list(board())
    if signature(items) != SIGNATURE:
        raise ValueError("changed final-hour prompts")
    include = (
        ("time", "other")
        if delivery == "auto"
        else ("initial", "send", "singular", "other")
    )
    arms = dict(MODES)
    if delivery != "auto":
        del arms["extended"]
    pairs = [("plain", "aligned")]
    if "extended" in arms:
        pairs += [("plain", "extended"), ("aligned", "extended")]
    return [row for row in items if row[0] in include], arms, pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--delivery", choices=("auto", "elated", "angry"), required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    a.work = a.work / a.delivery
    if a.out is None:
        a.out = Path(f"reports/voice_final_hour_{a.delivery}.json")
    prompts, modes, pairs = conditions(a.delivery)
    run(
        a,
        prompts=prompts,
        expected=signature(prompts),
        modes=modes,
        pairs=pairs,
        delivery=a.delivery,
        scope=experimental_clock,
    )


if __name__ == "__main__":
    main()
