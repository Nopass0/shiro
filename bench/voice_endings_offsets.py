"""Compare word recovery at eight ASR offsets without rerendering the speech.

Run bench.voice_endings with --audio first. Each 30 ms CTC emission clock
is sampled in 4 ms steps. Resample complete utterances, never CTC views.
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
from bench.voice_endings import ARMS, RATE, examples, signature
from bench.voice_links import save
from bench.voice_pacing_offsets import VIEWS
from shira.hearing import Listener
from shira.language import clean


def score(path, expected, listener, text):
    y, rate = sf.read(path, dtype="int16")
    if rate != RATE or hashlib.sha256(y.tobytes()).hexdigest() != expected:
        raise ValueError("mismatched PCM")
    x = y.astype("f") / 32768
    scores = []
    for ms in VIEWS:
        hyp = asr(listener, np.pad(x, (24 * ms, 0))).split()
        scores.append([edit(text, hyp), int(text[-1:] != hyp[-1:])])
    return scores


def summarize(table):
    # Axes: sentence, arm, CTC phase, [all errors, final words lost].
    totals = np.asarray(table)
    if totals.ndim != 4 or totals.shape[1:] != (len(ARMS), len(VIEWS), 2):
        raise ValueError("unexpected number of arms or views")
    draws = np.random.default_rng(58279).integers(
        0, len(totals), size=(10000, len(totals))
    )
    result = {}
    for col, name in enumerate(("errors", "last_word_errors")):
        values = totals[..., col]
        counts = {
            key: row.tolist() for key, row in zip(ARMS, values.sum(0), strict=True)
        }
        delta = {}
        for left, right in ((0, 1), (1, 2), (0, 2)):
            changes = (values[:, right] - values[:, left]).mean(1)
            interval = np.percentile(changes[draws].sum(1), [2.5, 97.5])
            delta[f"{ARMS[left]}_to_{ARMS[right]}"] = [
                float(changes.sum()),
                *map(float, interval),
            ]
        result[name] = {"by_view": counts, "paired_difference_mean_per_view": delta}
    return result


def evaluate(a):
    prompts = list(examples())
    raw = json.loads((a.work / "scores.json").read_text(encoding="utf8"))
    header = raw["header"]
    if header["asr"] != digest(a.asr / "tone.onnx") or header["prompts"] != signature(
        prompts
    ):
        raise ValueError("use the original paired prompts and decoder")
    listener = Listener(a.asr, 1, with_events=False)
    results = []
    words = 0
    count = 0
    for i, (_, text, _) in enumerate(prompts):
        seen = {}
        item = []
        tokens = clean(text.replace("\u0301", "")).split()
        words += len(tokens)
        for key in ARMS:
            row = raw["records"][key][i]
            identity = row["hash"]
            if identity not in seen:
                path = a.work / (identity + ".wav")
                seen[identity] = score(path, identity, listener, tokens)
                count += 1
            if seen[identity][0][0] != row["errors"]:
                raise ValueError("could not reproduce baseline alignment")
            item.append(seen[identity])
        results.append(item)
        if i % 16 == 15:
            print("Phase sweep", i + 1, flush=True)
    save(
        a.out,
        {
            **header,
            "views_ms": VIEWS,
            "words_per_view": words,
            "items": len(results),
            "utterance_bootstrap": 10000,
            "recordings": count,
            **summarize(results),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr", type=Path, default=Path(".local/models"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=Path("reports/voice_endings_offsets.json")
    )
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
