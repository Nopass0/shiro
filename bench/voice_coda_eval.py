"""Replay the reserved boundary experiment with correction learned from log-mel targets."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench import voice_coast_decode as decoder
from bench import voice_groups as audit
from bench.voice_coast import digest_params
from bench.voice_coast_board import SIGNATURE, board
from bench.voice_coast_decode import Blend, context, load
from bench.voice_coast_eval import alternatives
from bench.voice_coda_fit import TAPER
from shira import mel_lift

FULL = Blend(lexical=1.0, boundary=0.78, duration=0.8, pause=1.0, pad=10.0, minimum=3)
SOFT = Blend(
    lexical=0.66,
    boundary=0.5148,
    duration=0.70,
    pause=1.0,
    pad=9.0,
    minimum=4.0,
    clock_head=0.25,
)
ARMS = {"acoustic": FULL, "soft": SOFT}
MODES = dict.fromkeys(("plain", *ARMS), ("expressive", False, False, "expressive"))
PAIRS = (("plain", "acoustic"), ("plain", "soft"), ("acoustic", "soft"))


def plan(x, word, res, setting):
    n = min(6, len(word))
    hidden, clock = res
    start = -n - 1
    alpha = np.array(TAPER)[start:]
    beta = alpha * setting.lexical
    beta[-1] = setting.boundary
    y = x.copy()
    y[0, start:] += beta[:, None] * hidden[start:]
    alpha[:-2] *= setting.clock_head
    return y, (clock[start:-1], alpha[:-1])


def run(a):
    w = load(a.weights, a.fit)
    render = audit.render
    report = audit.report

    def synth(voice, *args):
        voice.lift = True
        return render(voice, *args)

    def scope(voice, mode):
        return context(w, lambda word: ARMS[mode])

    def summarize(data, **kw):
        rows = data["records"]
        for i, (g, *_) in enumerate(board()):
            if g == "other" and len({group[i]["hash"] for group in rows.values()}) > 1:
                raise ValueError("control unexpectedly changed")
        result = report(data, **kw)
        for left, right in PAIRS:
            row = result["checks"][f"{left}_to_{right}"]
            ids = row["changed_indices"]
            row["last"] = audit.category(
                *([rows[k][i] for i in ids] for k in (left, right))
            )
        return result

    with (
        patch.object(decoder, "plan", plan),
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
                "modes": {k: asdict(v) for k, v in ARMS.items()},
                "taper": list(TAPER),
                "lift": hashlib.sha256(mel_lift.WEIGHTS.tobytes()).hexdigest(),
            },
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--fit", type=Path, default=Path("reports/voice_coda_fit.json"))
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("reports/voice_coda_eval.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
