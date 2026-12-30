"""Rescore the 96 frozen spoken prompts at eight fixed T-One phases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.voice_cadence import MODES
from bench.voice_cadence_board import board
from bench.voice_clock import digest
from bench.voice_endings import signature
from bench.voice_endings_offsets import score
from bench.voice_links import save
from bench.voice_pacing_offsets import VIEWS
from shira.hearing import Listener
from shira.language import clean


def aggregate(results):
    x = np.asarray(results)
    if x.ndim != 4 or x.shape[1:] != (len(MODES), len(VIEWS), 2):
        raise ValueError("invalid phase observations")
    names = list(MODES)
    draws = np.random.default_rng(71867).integers(0, len(x), size=(10000, len(x)))
    out = {}
    for col, key in enumerate(("errors", "last_word_errors")):
        rows = x[..., col]
        totals = {tag: r.tolist() for tag, r in zip(names, rows.sum(0), strict=True)}
        deltas = {}
        for left, right in [
            (0, len(names) - 1),
            *((i - 1, i) for i in range(1, len(names))),
        ]:
            d = (rows[:, right] - rows[:, left]).mean(1)
            interval = np.percentile(d[draws].sum(1), [2.5, 97.5])
            changes = np.sign(d)
            deltas[f"{names[left]}_to_{names[right]}"] = {
                "mean_difference": float(d.sum()),
                "interval_95": interval.tolist(),
                "better": int((changes < 0).sum()),
                "worse": int((changes > 0).sum()),
            }
        out[key] = {"totals_by_view": totals, "paired_per_utterance": deltas}
    return out


def run(a):
    prompts = list(board())
    data = json.loads((a.work / "scores.json").read_text(encoding="utf8"))
    head = data["header"]
    if (
        signature(prompts) != head["signature"]
        or digest(a.asr / "tone.onnx") != head["asr"]
    ):
        raise ValueError("changed prompt or ASR model")
    records = data["records"]
    ear = Listener(a.asr, 1, with_events=False)
    scores = []
    count = 0
    words = 0
    for i, (group, _, text, _) in enumerate(prompts):
        if group in ("reactions", "protected"):
            continue
        item = []
        cache = {}
        ref = clean(text).split()
        words += len(ref)
        for mode in MODES:
            row = records[mode][i]
            key = row["hash"]
            if key not in cache:
                cache[key] = score(a.work / (key + ".wav"), key, ear, ref)
                count += 1
            if cache[key][0][0] != row["errors"]:
                raise ValueError("baseline ASR phase does not match")
            item.append(cache[key])
        scores.append(item)
        if len(scores) % 8 == 0:
            print("Phases", len(scores), flush=True)
            save(a.work / "phase-counts.json", scores)
    save(
        a.out,
        {
            **head,
            "recordings": count,
            "phases_ms": VIEWS,
            "utterances": len(scores),
            "reference_words": words,
            "bootstrap_utterances": 10000,
            **aggregate(scores),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument(
        "--out", type=Path, default=Path("reports/voice_cadence_offsets.json")
    )
    run(p.parse_args())


if __name__ == "__main__":
    main()
