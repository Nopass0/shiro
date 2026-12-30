"""Evaluate end-window corrections in real streaming speech, including the solver."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from bench import voice_groups as audit
from bench.voice_coast_board import SIGNATURE, board
from bench.voice_coast_eval import alternatives
from bench.voice_sustain_fit import digest_matrix
from bench.voice_sustain_live import Controller, apply, load
from shira import mel_lift

PROFILES = {
    "bands": Controller(strength=0.75),
    "hold": Controller(strength=0.88, stretch=1.3, trim=7.0, boost=0.75),
}
MODES = dict.fromkeys(("plain", *PROFILES), ("expressive", False, False, "expressive"))
PAIRS = (("plain", "bands"), ("plain", "hold"), ("bands", "hold"))


def run(a):
    w = load(a.weights, a.fit)
    render = audit.render
    report = audit.report

    def synth(voice, *args):
        voice.lift = True
        return render(voice, *args)

    def scope(voice, mode):
        return apply(voice, w, PROFILES[mode])

    def summarize(data, **kw):
        rows = data["records"]
        for i, (g, *_) in enumerate(board()):
            if (
                g in ("other", "stop")
                and len({group[i]["hash"] for group in rows.values()}) > 1
            ):
                raise ValueError(f"control {i} changed")
            if len({group[i]["duration"] for group in rows.values()}) > 1:
                raise ValueError(f"clock changed at {i}")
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
                "matrix": digest_matrix(w),
                "variants": {k: asdict(v) for k, v in PROFILES.items()},
                "lift": hashlib.sha256(mel_lift.WEIGHTS.tobytes()).hexdigest(),
            },
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
