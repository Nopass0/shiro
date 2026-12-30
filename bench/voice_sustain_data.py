"""Collect acoustic end windows with cl15 running on its own free clock.

The archive holds synthetic reference mels and the local pre-flow estimate,
never PCM. Stress is passed in by the source but durations are not. Keep the
cache off GitHub. The original train/valid split is preserved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench.voice_clock import ROOT, digest, entries
from bench.voice_decay import category
from bench.voice_gaps_data import Captured
from scripts.speech_shards import compact
from shira import mel_stream
from shira.mel_emphasis import SOURCE
from shira.mel_profile import STYLES
from shira.mel_sampler import DesktopVoice

SIZE = 60
LAST = 12
SEED = 90312


def free(voice, text, style, seed=None):
    state = {}
    original = voice.synth._condition
    stretch = mel_stream.stretch
    letters = mel_stream.letters

    def note(t, *args):
        state["text"] = t
        return letters(t, *args)

    def record(d):
        state["spans"] = d.copy()
        return stretch(d)

    def take(t, controls, stop):
        n, cond, z, *extras = original(t, controls, stop)
        result = voice.synth.settings
        if (
            n >= SIZE
            and not extras
            and not any(
                result.get(k)
                for k in (
                    "explicit",
                    "following",
                    "marked",
                    "cue",
                    "entering",
                    "link_incoming",
                    "link_outgoing",
                )
            )
            and state["text"] == text
            and sum(state["spans"]) == n
        ):
            x = z.reshape(-1, 100)[:n][-SIZE:] * 2 - 2
            state["prior"] = compact(x)
            if seed is not None:
                state["output"] = denoise(voice.synth, n, cond, z, stop, seed)
        raise Captured

    with (
        patch.object(voice.front, "stress", lambda _: text),
        patch.object(voice.synth, "_condition", take),
        patch.object(mel_stream, "stretch", record),
        patch.object(mel_stream, "letters", note),
    ):
        try:
            next(voice.stream(text.replace("+", ""), style=style, seed=SEED))
        except Captured:
            return state
        raise ValueError("missing prior")


def denoise(synth, n, cond, z, stop, seed):
    """Stop just before Vocos. Same cl15 flow, full pass and no PCM."""
    sung = []

    def grab(mel):
        if len(mel) != n:
            raise ValueError("expected the complete flow")
        sung.append(compact(mel[-SIZE:]))
        raise Captured

    with (
        patch.object(synth, "first", 2048),
        patch.object(synth.voc, "render", grab),
    ):
        try:
            next(synth._emit(n, cond, z, np.random.default_rng(seed), stop))
        except Captured:
            return sung[0]
        raise ValueError("missing flow")


def load(path, root):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    if data["source"].item() != SOURCE or data["manifest"].item() != digest(
        root / "cl15/report.json"
    ):
        raise ValueError("mismatched source")
    return data


def flow(a, voice):
    data = load(a.cache, a.root)
    result = np.empty_like(data["prior"])
    for i, (text, style) in enumerate(zip(data["text"], data["style"], strict=True)):
        state = free(voice, str(text), str(style), SEED + i)
        if "prior" not in state or not np.array_equal(state["prior"], data["prior"][i]):
            raise ValueError(f"prior changed at {i}")
        result[i] = state["output"]
        if i % 180 == 0:
            print("flow", i, flush=True)
    np.savez(a.flow, output=result, source=digest(a.cache))
    print("done", len(result), digest(a.flow), flush=True)


def rows(root, voice):
    rng = np.random.default_rng(SEED)
    shards = json.loads((root / "cl15/report.json").read_text())["shards"]
    for group, split, style, row in entries(root, shards):
        if group == "direct" or row["alignment"] < 0.7 or row["cer"] > 0.05:
            continue
        if split == "train" and rng.random() > 0.29:
            continue
        t = row["stress"]
        kind = category(t, row["dur"])
        if not kind or not 15 <= len(t) <= 112:
            continue
        label, d = kind
        if len(d) < LAST or d.sum() < SIZE or d.sum() != len(row["mel"]):
            continue
        style = style if style in STYLES else "neutral"
        state = free(voice, t, style)
        if "prior" not in state:
            continue
        yield (
            split,
            label,
            t,
            style,
            d[-LAST:].astype(np.int16),
            state["spans"][-LAST:].astype(np.int16),
            row["mel"][-SIZE:].copy(),
            state["prior"],
        )


def collect(a):
    voice = DesktopVoice(
        a.base, turn_pauses=False, threads=1, reactions=False, request_joins=False
    )
    voice.fast_cpu = False
    if voice.identity != SOURCE or not voice.boundaries or not voice.tint:
        raise ValueError("requires cl15 with all calibrated voice profiles")
    if a.flow:
        return flow(a, voice)
    acc = []
    for record in rows(a.root, voice):
        acc.append(record)
        if len(acc) % 200 == 0:
            print(len(acc), flush=True)
    keys = ("split", "kind", "text", "style", "actual", "predicted", "target", "prior")
    data = dict(zip(keys, map(np.stack, zip(*acc, strict=True)), strict=True))
    if set(data["split"]) != {"train", "valid"}:
        raise ValueError("expected both cl15 source splits")
    np.savez(
        a.cache, **data, source=SOURCE, manifest=digest(a.root / "cl15/report.json")
    )
    print("windows", len(acc), digest(a.cache), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--flow", type=Path)
    collect(p.parse_args())


if __name__ == "__main__":
    main()
