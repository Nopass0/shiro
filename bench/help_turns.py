"""Trace every turn, including early finalizations, on long synthetic prompts.

The old challenge treats split requests as failed. Keep that score; also
count what the streaming controller can answer if context survives a pause.
No real customer speech is written here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench.help_voice_data import BLOCK, Stream, phrases, speakable, speaker, synth


def trace(stream, wave):
    # Preserve the deployed front-end and decoder, record the order in which
    # results are emitted. Time is measured in accepted microphone frames.
    turns = []
    stream.front.reset()
    stream.events.clear()
    stream.net.asr.rows.clear()
    x = np.pad(wave, (8192, 16000))
    for k in range(0, len(x) - BLOCK + 1, BLOCK):
        stream.front.packet(x[k : k + BLOCK])
        if k + BLOCK * 2 > len(x):
            stream.front.end()
        for message in stream.events:
            event = message.get("event")
            if event in ("voicing", "heard", "stop", "incomplete", "ended", "partial"):
                turns.append(
                    [
                        k // BLOCK + 1,
                        event,
                        message.get("id", 0),
                        message.get("text", ""),
                        message.get("code", 0),
                    ]
                )
        stream.events.clear()
    return turns


def run(args):
    directory = args.destination / args.split / args.voice
    directory.mkdir(exist_ok=True, parents=True)
    model = hashlib.sha256(args.graph.read_bytes()).hexdigest()
    stream = Stream(args.graph)
    gen = speaker(args.voices, args.voice, args.online)
    start = time.perf_counter()
    cases = phrases(args.split)
    if args.limit:
        cases = cases[: args.limit]
    for i, (key, prompt) in enumerate(cases):
        path = directory / f"{i:04d}.json"
        stamp = {
            "key": key,
            "prompt": prompt,
            "voice": args.voice,
            "graph": model,
            "index": i,
        }
        if path.exists():
            value = json.loads(path.read_text(encoding="utf8"))
            if any(value.get(k) != v for k, v in stamp.items()):
                raise ValueError("stale synthetic trace")
            continue
        wave = synth(gen, speakable(prompt), (1.0, 0.96, 1.05, 1.0)[i % 4])
        peak = max(1, abs(wave.astype(np.int32)).max())
        wave = np.rint(wave.astype(np.float32) * (15100 / peak)).astype("<i2")
        stamp["samples"] = len(wave)
        stamp["turns"] = trace(stream, wave)
        path.write_text(json.dumps(stamp, ensure_ascii=False) + "\n", encoding="utf8")
        if (i + 1) % 10 == 0 or not i:
            print(args.voice, i + 1, round(time.perf_counter() - start, 1), flush=True)
    print("complete", len(cases), args.voice, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument(
        "split",
        choices=("blind", "audio_hold", "compound", "detours", "varied", "longtest"),
    )
    p.add_argument("voice", choices=("dmitri", "denis", "natasha"))
    p.add_argument("--graph", type=Path, required=True)
    p.add_argument("--voices", type=Path, required=True)
    p.add_argument("--online", action="store_true")
    p.add_argument("--limit", type=int)
    run(p.parse_args())
