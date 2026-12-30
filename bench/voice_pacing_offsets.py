"""Timing sensitivity on a completed pacing study.

The decoder emits 10 CTC frames per 300 ms packet. Vary the
alignment to this grid, then aggregate all views of an utterance *together*.
Only timing at the input to the decoder changes. Neither the synthesis seed
nor the utterance is changed, and no rendering is discarded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.voice_articulation import asr, edit
from bench.voice_clock import digest
from bench.voice_links import save
from bench.voice_pacing import RATE, TAGS, examples
from shira.hearing import Listener
from shira.language import clean

VIEWS = (0, 4, 8, 12, 16, 20, 24, 28)


def evaluate(a):
    raw = json.loads((a.work / "scored.json").read_text(encoding="utf8"))
    if digest(a.asr / "tone.onnx") != raw["asr"]:
        raise ValueError("use the same decoder as the paired study")
    listener = Listener(a.asr, 1, with_events=False)
    scores = []
    words = 0
    for i, (_, text, _) in enumerate(examples()):
        ref = clean(text).split()
        words += len(ref)
        pair = []
        for tag in TAGS:
            row = raw["results"][tag][i]
            if tag == "pacing" and not row["removed"]:
                pair.append(pair[0])
                continue
            samples, sr = sf.read(a.work / f"{i:02}-{tag}.wav", dtype="int16")
            if (
                sr != RATE
                or hashlib.sha256(samples.tobytes()).hexdigest() != row["hash"]
            ):
                raise ValueError("expected original PCM at 24 kHz")
            x = samples.astype("f") / 32768
            counts = [row["errors"]]
            for ms in VIEWS[1:]:
                hyp = asr(listener, np.pad(x, (24 * ms, 0)))
                counts.append(edit(ref, hyp.split()))
            pair.append(counts)
        scores.append(pair)
        if i % 10 == 0:
            print("Phase sweep", i, flush=True)
    totals = np.asarray(scores)
    delta = (totals[:, 1] - totals[:, 0]).mean(-1)
    rng = np.random.default_rng(75383)
    draws = rng.integers(0, len(delta), (10000, len(delta)))
    ci = np.percentile(delta[draws].sum(-1), [2.5, 97.5])
    save(
        a.out,
        {
            "views_ms": VIEWS,
            "words_per_view": words,
            "items": len(scores),
            "asr": raw["asr"],
            "source": raw["source"],
            "errors": dict(zip(TAGS, totals.sum(0).tolist(), strict=True)),
            "paired_difference_mean_errors_per_view": [
                float(np.sum(delta)),
                *map(float, ci),
            ],
            "utterance_bootstrap": 10000,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument(
        "--out", type=Path, default=Path("reports/voice_pacing_offsets.json")
    )
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
