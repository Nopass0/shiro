"""Collect acoustic evidence (offline development only, no user recordings).
All 356 FLEURS dev clips, duplicate transcripts grouped before choosing a split.
The live microphone must never call this module or write these arrays.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench.fleurs import recordings
from bench.hearing import edit
from shira.hearing import Listener
from shira.language import clean


class Capture:
    def __init__(self, session):
        self.session = session
        self.rows = []

    def run(self, *args):
        rows, state = self.session.run(*args)
        self.rows.append(rows[0].copy())
        return rows, state


def fold(text):
    return int(hashlib.sha256(clean(text).encode("utf8")).hexdigest()[:12], 16) % 5


def run(args):
    net = Listener(args.base, args.threads, with_events=False)
    net.asr = Capture(net.asr)
    dest = args.output
    dest.mkdir(exist_ok=True, parents=True)
    counts = [0, 0, 0]
    start = time.perf_counter()
    for i, (name, text, signal) in enumerate(recordings(args.folder)):
        target = dest / f"{i:03d}.npz"
        ref = clean(text)
        if target.is_file():
            with np.load(target, allow_pickle=False) as pack:
                assert str(pack["name"]) == name and str(pack["ref"]) == ref
                baseline = str(pack["baseline"])
        else:
            net.asr.rows.clear()
            baseline = clean(net.transcribe(signal))
            rows = np.concatenate(net.asr.rows, axis=0)
            assert rows.shape[1] == 35
            np.savez(
                target,
                rows=rows,
                ref=ref,
                name=name,
                fold=fold(text),
                baseline=baseline,
            )
        counts[0] += 1
        counts[1] += len(ref.split())
        counts[2] += edit(ref.split(), baseline.split())
        if i % 10 == 0 or i == 355:
            print(i, counts, round(time.perf_counter() - start, 2), flush=True)
    (dest / "counts.json").write_text(
        json.dumps(dict(zip(("files", "words", "errors"), counts))) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--folder", type=Path, default=Path("data/raw/fleurs"))
    p.add_argument("--threads", type=int, default=1)
    run(p.parse_args())
