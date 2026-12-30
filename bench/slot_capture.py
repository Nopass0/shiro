"""Capture public synthetic audio CTC rows for the dictation experiment."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench.help_voice_data import Stream
from bench.race_speech import speaker, synth
from bench.slot_examples import rows


def record(args):
    items = rows(args.part)
    start = time.monotonic()
    graph = hashlib.sha256(args.graph.read_bytes()).hexdigest()
    stream = Stream(args.graph)
    path = args.out / args.part
    path.mkdir(exist_ok=True, parents=True)
    voices = {}
    count = 0
    for idx, item in enumerate(items):
        if idx % args.total != args.fold:
            continue
        file = path / f"{idx:04d}.npz"
        cfg = json.dumps(item, sort_keys=True)
        if file.exists():
            with np.load(file, allow_pickle=False) as f:
                assert str(f["spec"]) == cfg and str(f["graph"]) == graph
            continue
        v = item["voice"]
        if v not in voices:
            voices[v] = speaker(args.voices, v, args.online)
        x = synth(voices[v], item["text"], item["rate"])
        raw, matrix = stream.process(x)
        bursts = sum(int(m.get("event") == "heard") for m in stream.events)
        if len(matrix) > 27 * 10:
            matrix = np.empty((0, 35), np.float32)
            raw = ""
        tmp = file.with_suffix(".temp")
        with tmp.open("wb") as dst:
            np.savez(
                dst,
                spec=cfg,
                graph=graph,
                raw=raw,
                bursts=bursts,
                matrix=matrix.astype("<f2"),
                duration=len(x),
            )
        tmp.replace(file)
        count += 1
        if count % 25 == 1:
            print(args.part, idx, count, round(time.monotonic() - start, 1), flush=True)
    print("completed", count, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("train", "dev", "test"))
    p.add_argument("--total", type=int, default=1)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--voices", type=Path, default=Path("data/raw/piper"))
    p.add_argument("--graph", type=Path, default=Path(".local/models/tone.onnx"))
    p.add_argument("--out", type=Path, default=Path("runs/relay/dictation"))
    p.add_argument("--online", action="store_true")
    a = p.parse_args()
    assert 0 <= a.fold < a.total
    record(a)
