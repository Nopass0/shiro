"""Replay the precomputed paired request experiment through the ordinary client."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np

from bench.voice_clock import digest
from bench.voice_endings import signature
from bench.voice_links import save
from bench.voice_req_board import SIGNATURE, board
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice


def render(voice, style, text, rate):
    start = process_time()
    stream = voice.stream(text, style=style, rate=rate)
    head = next(stream)
    first = 1000 * (process_time() - start)
    samples = np.concatenate([head, *stream])
    elapsed = process_time() - start
    return (
        hashlib.sha256(samples.tobytes()).hexdigest(),
        first,
        elapsed * 24000 / len(samples),
    )


def describe(x):
    return dict(
        zip(
            ("mean", "median", "p95"),
            (round(float(v), 6) for v in (np.mean(x), *np.percentile(x, [50, 95]))),
            strict=True,
        )
    )


def run(a):
    rows = list(board())
    if signature(rows) != SIGNATURE:
        raise ValueError("changed board")
    cache = json.loads((a.work / "scores.json").read_text(encoding="utf8"))["records"]
    voice = DesktopVoice(a.base, turn_pauses=False, threads=1)
    if (
        voice.identity != SOURCE
        or not voice.request_joins
        or not voice.boundaries
        or not voice.tint
    ):
        raise ValueError("need stock calibrated cl15")
    voice.fast_cpu = False
    list(voice.stream("Расскажи мне о своей семье."))
    modes = ("plain", "close")
    times = {k: [] for k in modes}
    ratios = {k: [] for k in modes}
    changed = []
    for i, (_, style, text, rate) in enumerate(rows):
        hashes = set()
        for mode in modes[:: 1 if i % 2 else -1]:
            voice.request_joins = mode == "close"
            found, first, ratio = render(voice, style, text, rate)
            if found != cache[mode][i]["hash"]:
                raise ValueError(f"changed audio {mode} at {i}")
            hashes.add(found)
            times[mode].append(first)
            ratios[mode].append(ratio)
        if len(hashes) > 1:
            changed.append(i)
        if (i + 1) % 8 == 0:
            print("Replayed", i + 1, flush=True)
    save(
        a.out,
        {
            "board": SIGNATURE,
            "source": SOURCE,
            "boundary_weights": digest(a.base / "voice_boundaries.npz"),
            "tint": digest(a.base / "voice_tint.npz"),
            "exact_per_arm": len(rows),
            "changed_indices": changed,
            "process_ms_to_first_block": {k: describe(v) for k, v in times.items()},
            "process_rtf": {k: describe(v) for k, v in ratios.items()},
            "scope": "Interleaved one-thread process CPU, warmed on Linux. Client PCM equality to each experimental arm. Seed from text. Timing excludes device and session startup.",
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument(
        "--work",
        type=Path,
        required=True,
        help="experiment directory of bench.voice_req_eval",
    )
    p.add_argument("--out", type=Path, default=Path("reports/voice_req_live.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
