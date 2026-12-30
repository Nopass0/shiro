"""Cache only features and VAD gates for repeated causal stop probes, never commands."""

from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np

from bench.brake_stream import cases
from bench.preview_rows import NAMES, PACKET, SilentSpot
from shira.duplex import Front
from shira.prefix import Mel


def render(pipe, mic, ref):
    pipe.reset()
    speech = np.zeros(len(mic) // PACKET, dtype=np.uint16)
    cut = []
    wave = np.zeros_like(mic)
    for frame, off in enumerate(range(0, len(mic), PACKET)):
        active = pipe.active
        end = off + PACKET
        pipe.packet(
            mic[off:end], None if ref is None else ref[off:end], playing=ref is not None
        )
        if active and not pipe.active:
            cut.append(frame + 1)
        if active and pipe.active and pipe.echo_ttl == 0:
            speech[frame] = pipe.duration
        if pipe.ring["mic"]:
            wave[off:end] = pipe.ring["mic"][-1]
    pieces = np.split(wave, np.asarray(cut, dtype=int) * PACKET)
    spec = np.concatenate([Mel().frames(v) for v in pieces if len(v)])
    reset = np.zeros_like(speech, dtype=bool)
    reset[0] = True
    if cut:
        reset[[i for i in cut if i < len(reset)]] = True
    return spec, speech, reset


def cache(a):
    pipe = Front(a.base, a.models, lambda *_: None, lambda *_: None, lambda *_: None)
    pipe.preview = pipe.gain = None
    pipe.spot = SilentSpot()
    meta = []
    parts = []
    start = time.perf_counter()
    f = None if a.golos else a.root / a.split / "index.json"
    index = [] if f is None else json.loads(f.read_text(encoding="utf-8"))
    for i, (kind, target, first, mic, ref) in enumerate(cases(a)):
        group = kind
        if i < len(index):
            row = index[i]
            group = row.get("voice", kind)
        x, s, r = render(pipe, mic, ref)
        parts.append((x.astype("e"), s, r))
        meta.append((kind, group, target, first if first is not None else -1, len(s)))
        if i % 400 == 0:
            print(i, kind, round(time.perf_counter() - start, 1), flush=True)
    fields = ("kind", "group", "target", "first", "n")
    arrays = {
        k: np.asarray(v) for k, v in zip(fields, zip(*meta, strict=True), strict=True)
    }
    arrays.update(
        {
            k: np.concatenate(c)
            for k, c in zip(
                ("x", "speech", "reset"), zip(*parts, strict=True), strict=True
            )
        }
    )
    a.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(a.out, **arrays)
    print(
        len(parts),
        int(sum(arrays["n"])),
        a.out.stat().st_size,
        sha256(a.out.read_bytes()).hexdigest(),
        round(time.perf_counter() - start, 1),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path("runs/phrases/winbase"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--split", choices=NAMES, default="test")
    p.add_argument(
        "--golos", nargs="+", choices=["dev", "test", "train0", "train1", "train2"]
    )
    p.add_argument("--synthetic", action="store_true")
    cache(p.parse_args())


if __name__ == "__main__":
    main()
