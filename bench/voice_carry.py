"""Does a hypothetical internal boundary improve a weak final vowel?

This experiment only changes the acoustic clock and encoding. No extraneous
letters are sent to the decoder. Use --audio to retain every generated take
for listening. Paired arms share all initial random rows before the last word.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench import voice_groups as audit
from bench.voice_carry_board import SIGNATURE, board
from shira import mel_contact, mel_lift
from shira.mel import durations, letters
from shira.mel_final import _PROTECTED, VOWELS
from shira.mel_links import ramp
from shira.mel_rhythm import alternative

END = re.compile(r" ([а-яё]+)[.!?]\Z")
MODES = dict.fromkeys(
    ("plain", "carry", "soft"), ("expressive", False, False, "expressive")
)
PAIRS = (("plain", "carry"), ("plain", "soft"), ("carry", "soft"))


def candidate(plain, hints):
    """Restrict the first trial to an unstressed, word-final vowel."""
    hit = END.search(plain)
    if not hit or len(plain) != len(hints):
        return 0
    word = hit[1]
    if (
        not 3 <= len(word) <= 15
        or hit.start() < 3
        or word in _PROTECTED
        or not plain[hit.start() - 1].isalpha()
        or word[-1] not in VOWELS
        or hints[-2, 2]
        or np.sum(hints[hit.start() + 1 : -1, 2]) != 1
        or sum(ch in VOWELS for ch in word) < 2
    ):
        return 0
    return min(len(word), 8)


def plan(mode, text, style, enc, x, profile, rate, n):
    """Change the right boundary hidden state, not the spoken token list."""
    cue = text[:-1] + ", д+альше" + text[-1]
    y, log_d = alternative(cue, style, enc)
    hints = letters(cue)[1]
    d = durations(profile.timing(hints, y, log_d), hints, rate, text=cue, phrasing=0.65)
    end = x.shape[1] - 1
    where = slice(end - n, end)
    weight = ramp((np.arange(-n, 0) + 7.0) / 4.0)
    trail = 1.0 if mode == "carry" else 0.79
    strength = 0.9 if mode == "carry" else 0.65
    result = x.copy()
    result[:, where] += (strength * weight)[None, :, None] * (y[:, where] - x[:, where])
    result[:, -1] += trail * (y[:, end] - x[:, -1])
    scale = rate / 1.09
    target = np.clip(d[where].astype("f"), 1, 16 * scale)
    if text[-3] in VOWELS:
        target[-1] = np.clip(target[-1], 10 * scale, 14 * scale)
    else:
        target[-1] = np.clip(target[-1], 5.2 * scale, 9 * scale)
    return result, (target, weight)


def timing(mode, plan, d, rate):
    target, weight = plan
    n = len(weight)
    mix = weight * (0.78 if mode == "carry" else 0.54)
    part = slice(-n - 1, -1)
    q = d.copy()
    q[part] = np.rint(d[part] + mix * (target - d[part]))
    q[-1] = round((12 if mode == "carry" else 10) * rate / 1.09)
    if q.min() < 0 or q.sum() > 2048:
        raise ValueError("invalid corrected clock")
    return q


class Carry:
    tap = True

    def __init__(self, voice, mode, n):
        self.voice, self.mode, self.n = voice, mode, n

    def features(self, text, style, enc, x):
        y, self.plan = plan(
            self.mode,
            text,
            style,
            enc,
            x,
            self.voice.profile,
            self.voice.synth.settings["rate"],
            self.n,
        )
        return y

    def clock(self, spans, rate):
        return timing(self.mode, self.plan, spans, rate)

    def spectrum(self, spans, prior):
        return prior


@contextmanager
def scope(voice, mode):
    original = mel_contact.locate

    def locate(plain, hints):
        found = original(plain, hints)
        if found is not None:
            return found
        n = candidate(plain, hints)
        return Carry(voice, mode, n) if n else None

    with patch.object(mel_contact, "locate", locate):
        yield


def alternatives(group, ref):
    """Score terminal deletion, loss of a liquid, and a shortened syllable."""
    if group == "other":
        return []
    word = ref.split()[-1]
    if len(word) < 3 or word[-1] not in VOWELS:
        return []
    raw = [ref[:-1], ref[:-2]]
    if word[-2] in "лр":
        raw.append(ref[:-2] + ref[-1])
    return raw


def run(a):
    render = audit.render
    report = audit.report

    def synth(voice, *args):
        voice.lift = True
        return render(voice, *args)

    def check(data, **kw):
        rows = data["records"]
        for key, group in rows.items():
            for i, (g, *_) in enumerate(board()):
                if g == "other" and group[i]["hash"] != rows["plain"][i]["hash"]:
                    raise ValueError(f"control {i} altered by {key}")
        result = report(data, **kw)
        for left, right in PAIRS:
            row = result["checks"][f"{left}_to_{right}"]
            ids = row["changed_indices"]
            row["output_gaps"] = {
                key: audit.interval(
                    *([rows[k][i][key] for i in ids] for k in (left, right))
                )
                for key in (
                    "trailing_ms",
                    "duration",
                    "final_voiced_ms",
                    "final_low_ms",
                    "cpu_first",
                )
            }
            row["last"] = audit.category(
                *([rows[k][i] for i in ids] for k in (left, right))
            )
        return result

    with (
        patch.object(audit, "render", synth),
        patch.object(audit, "report", check),
        patch.object(audit, "alternatives", alternatives),
    ):
        audit.run(
            a,
            prompts=list(board()),
            expected=SIGNATURE,
            modes=MODES,
            pairs=PAIRS,
            scope=scope,
            tint=True,
            contacts=True,
            fingerprint={
                "carry": list(MODES),
                "lift": hashlib.sha256(mel_lift.WEIGHTS.tobytes()).hexdigest(),
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(".local/models"))
    parser.add_argument("--asr", type=Path, default=Path(".local/models"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--audio", action="store_true")
    parser.add_argument("--resume", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("reports/voice_carry.json"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
