"""Run reserved listeners on the frozen cl15 teacher and two transfer blends."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from bench import voice_groups as audit
from bench.voice_carry import alternatives as vowel
from bench.voice_coast import digest_params
from bench.voice_coast_board import SIGNATURE, board
from bench.voice_coast_decode import Blend, context, load
from shira import mel_lift
from shira.mel_final import VOWELS

MODES = dict.fromkeys(
    ("plain", "transfer", "tip"), ("expressive", False, False, "expressive")
)
PAIRS = (("plain", "transfer"), ("plain", "tip"), ("transfer", "tip"))
PRIMARY = Blend(0.75, 0.80, 0.78, 1.0, 12.0)
TIP = Blend(0.77, 0.79, 0.78, 1.0, 10.0, 4.0, False, 5.5, 0.25)


def choose(word, mode):
    if mode == "transfer":
        return PRIMARY
    if mode == "tip":
        return TIP
    raise ValueError("unrecognised treatment")


def alternatives(group, ref):
    if group != "stop" or ref[-1] in VOWELS:
        return vowel(group, ref)
    # A deleted consonant or a clipped syllable.
    return list(dict.fromkeys((ref[:-1], ref[:-2], ref[:-2] + ref[-1])))


def run(a):
    w = load(a.weights, a.fit)
    render = audit.render
    report = audit.report

    def synth(voice, *args):
        voice.lift = True
        return render(voice, *args)

    def scope(voice, mode):
        return context(w, lambda word: choose(word, mode))

    def summarize(data, **kw):
        rows = data["records"]
        for key, group in rows.items():
            for i, (g, *_) in enumerate(board()):
                if g == "other" and group[i]["hash"] != rows["plain"][i]["hash"]:
                    raise ValueError(f"control {i} altered by {key}")
        result = report(data, **kw)
        for left, right in PAIRS:
            row = result["checks"][f"{left}_to_{right}"]
            ids = row["changed_indices"]
            row["end_deltas"] = {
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
        patch.object(audit, "report", summarize),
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
                "coast": digest_params(w),
                "modes": {"transfer": asdict(PRIMARY), "tip": asdict(TIP)},
                "lift": hashlib.sha256(mel_lift.WEIGHTS.tobytes()).hexdigest(),
            },
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--fit", type=Path, default=Path("reports/voice_coast_fit.json"))
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("reports/voice_coast.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
