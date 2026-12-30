"""Replay the complete command path offline. Never send actions or transcripts."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from bench.brake_stream import cases
from bench.preview_rows import NAMES, PACKET
from shira.duplex import STOP, Decoder, Front
from shira.hearing import Listener
from shira.language import clean


def summary(rows):
    out = {"n": len(rows), "voices": sum(bool(r[0]) for r in rows)}
    for idx, key in enumerate(("kws", "decoder", "either"), 1):
        fires = [r[idx] for r in rows if r[idx] is not None]
        out[key] = {"fires": len(fires)}
        if fires:
            out[key]["packet_ms_p10_p50_p90"] = (
                np.percentile(fires, [10, 50, 90]).round(2).tolist()
            )
            out[key]["before_450ms"] = sum(t <= 450 for t in fires)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path("runs/phrases/winbase"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--split", choices=NAMES, default="test")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--short", action="store_true")
    p.set_defaults(golos=None)
    a = p.parse_args()
    events = []

    def log(origin, msg):
        if msg["event"] in ("voicing", "stop"):
            events.append((origin, msg["event"], tick))

    decoder = Decoder(
        Listener(a.base, 1, with_events=False), lambda msg: log("decoder", msg)
    )
    pipe = Front(
        a.base,
        a.models,
        lambda msg: log("front", msg),
        decoder.consume,
        lambda *_: None,
    )
    rows = defaultdict(list)
    text_counts = defaultdict(int)
    started = time.perf_counter()
    for i, (label, target, first, mic, reference) in enumerate(cases(a)):
        if a.short and not (target or label.startswith("tts")):
            continue
        pipe.cancel()
        events.clear()
        for off in range(0, len(mic), PACKET):
            end = off + PACKET
            tick = (end - first) / 16
            pipe.packet(
                mic[off:end],
                None if reference is None else reference[off:end],
                playing=reference is not None,
            )
        if pipe.active:
            pipe.end()

        def first_at(k):
            return min(
                (t for source, kind, t in events if kind == "stop" and source in k),
                default=None,
            )

        record = (
            sum(kind == "voicing" for _, kind, t in events),
            first_at({"front"}),
            first_at({"decoder"}),
            first_at({"decoder", "front"}),
        )
        rows[label].append(record)
        rows["targets" if target else "others"].append(record)
        if label == "tts_other" and record[-1] is not None:
            # Only synthetic input is keyed by list position. Distinguish
            # independently valid STOP aliases from accidental triggers.
            text = json.loads(
                (a.root / a.split / "index.json").read_text(encoding="utf-8")
            )[i]["text"]
            text_counts["stop_alias" if clean(text) in STOP else "other"] += 1
        if i % 80 == 0 or i == 134:
            print(
                i,
                round(time.perf_counter() - started, 2),
                summary(rows["targets"]),
                flush=True,
            )
    result = {
        "split": a.split,
        "speech": "T-One",
        "short": a.short,
        "timing": "packet clock at delivery, no CPU/wall delay, finish flush only at stream end",
        "files": {
            f.name: sha256(f.read_bytes()).hexdigest()
            for f in [
                a.models / "commands.onnx",
                a.base / "tone.onnx",
                a.base / "vad.onnx",
            ]
        },
        "synthetic_others_fired": dict(text_counts),
        "groups": {k: summary(v) for k, v in rows.items()},
    }
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["groups"]["targets"], result["groups"]["others"])


if __name__ == "__main__":
    main()
