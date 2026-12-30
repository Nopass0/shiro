"""Rescore the three phonetic contrasts at eight phases of a second ASR pass.

Run bench.voice_sync with --audio first. Each paired sample is an entire utterance.
No phase, alternative spelling or model output participates in synthesis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from bench.voice_articulation import asr, edit
from bench.voice_clock import digest
from bench.voice_endings import signature
from bench.voice_groups import RATE, alternatives, margin
from bench.voice_links import save
from bench.voice_pacing_offsets import VIEWS
from bench.voice_sync_board import SIGNATURE, board
from shira.hearing import Listener
from shira.language import clean


def score(path, row, listener, candidates):
    pcm, rate = sf.read(path, dtype="int16")
    if rate != RATE or hashlib.sha256(pcm.tobytes()).hexdigest() != row["hash"]:
        raise ValueError("mismatched PCM")
    x = pcm.astype("f") / 32768
    scores = []
    original = listener.reset

    def observe():
        original()
        listener.turn_scores = []
        listener.score_limit = 100

    try:
        with patch.object(listener, "reset", observe):
            for ms in VIEWS:
                hyp = asr(listener, np.pad(x, (24 * ms, 0)))
                confidence = margin(listener, candidates, listener.turn_scores)
                scores.append([edit(candidates[0].split(), hyp.split()), confidence])
    finally:
        original()
    if scores[0] != [row["errors"], row["margins"][0]]:
        raise ValueError("could not reproduce original alignment")
    return scores


def contrast(table):
    """Keep all phase observations paired when resampling sentences."""
    values = np.asarray(table)
    if values.shape[1:] != (2, len(VIEWS), 2):
        raise ValueError("missing phase")
    draws = np.random.default_rng(53901).integers(
        0, len(values), size=(10000, len(values))
    )
    out = {"items": len(values)}
    for name, data in (
        ("errors", values[..., 0]),
        ("margin", values[..., 1]),
        ("losses", (values[..., 1] < 0).astype(float)),
    ):
        phases = data.mean(0) if name == "margin" else data.sum(0)
        paired = (data[:, 1] - data[:, 0]).mean(-1)
        boots = paired[draws].mean(1) if name == "margin" else paired[draws].sum(1)
        out[name] = {
            "by_phase": phases.round(5).tolist(),
            "means": phases.mean(1).round(5).tolist(),
            "delta_ci95": np.percentile(boots, [2.5, 97.5]).round(5).tolist(),
        }
    return out


def evaluate(a):
    prompts = list(board())
    raw = json.loads((a.work / "scores.json").read_text(encoding="utf8"))
    header = raw["header"]
    if (
        header["asr"] != digest(a.asr / "tone.onnx")
        or header["signature"] != SIGNATURE
        or signature(prompts) != SIGNATURE
    ):
        raise ValueError("use the original prompts and decoder")
    listener = Listener(a.asr, 1, with_events=False)
    tables, words = {}, {}
    cache = {}
    checkpoint = a.work / "offsets.json"
    if a.resume:
        prior = json.loads(checkpoint.read_text(encoding="utf8"))
        if prior["header"] != header or prior["views_ms"] != list(VIEWS):
            raise ValueError("mismatched offset checkpoint")
        cache = prior["rows"]
    for i, (group, _, text, _) in enumerate(prompts):
        target = clean(text.replace("\u0301", ""))
        other = alternatives(group, target)
        if not other:
            continue
        pair = []
        words[group] = words.get(group, 0) + len(target.split())
        for key in ("plain", "aligned"):
            row = raw["records"][key][i]
            identity = row["hash"]
            if identity not in cache:
                cache[identity] = score(
                    a.work / (identity + ".wav"), row, listener, [target, *other]
                )
            pair.append(cache[identity])
        tables.setdefault(group, []).append(pair)
        if i % 4 == 3:
            print("Phase sweep", i + 1, flush=True)
            save(checkpoint, {"header": header, "views_ms": VIEWS, "rows": cache})
    if set(tables) != {"send", "singular", "play"} or any(
        len(v) != 24 for v in tables.values()
    ):
        raise ValueError("missing prompt contrast")
    save(
        a.out,
        {
            **header,
            "views_ms": VIEWS,
            "words_per_view": words,
            "records": len(cache),
            "arms": ["plain", "aligned"],
            "utterance_bootstrap": 10000,
            "results": {group: contrast(table) for group, table in tables.items()},
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr", type=Path, default=Path(".local/models"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--out", type=Path, default=Path("reports/voice_sync_offsets.json")
    )
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
