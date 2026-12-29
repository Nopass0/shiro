"""Replay held-out ESC-10 and FLEURS with actual client hops and resampling."""

from __future__ import annotations

import csv
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

from bench.ambient import GROUPS
from bench.fleurs import recordings
from scripts.get_vocal import GRAPH, sha
from scripts.sound_data import ROOT
from shira.ocr import session

BASE = Path("data/cache")
GRAPH_PATH = Path(".local/models/yamnet.onnx")


def blocks(x):
    assert x.dtype == np.dtype("<i2") and x.shape == (80000,)
    for end in range(31 * 512, len(x) + 1, 5120):
        v = x[end - 15600 : end].astype("f")
        if abs(v).max() > 210:
            yield end, v / 32768.0


def get(process, path):
    with wave.open(str(path), "rb") as f:
        assert (
            f.getnchannels() == 1
            and f.getframerate() == 44100
            and f.getsampwidth() == 2
            and f.getnframes() == 44100 * 5
        )
        process.stdin.write(f.readframes(f.getnframes()))
        process.stdin.flush()
        result = process.stdout.read(80000 * 2)
    return np.frombuffer(result, dtype="<i2")


def prepare(path=BASE / "streamed.npz"):
    if sha(GRAPH_PATH.read_bytes()) != GRAPH:
        raise ValueError("unexpected graph")
    net = session(GRAPH_PATH, 1)
    path.parent.mkdir(exist_ok=True, parents=True)
    exe = path.parent / ("blocks.exe" if sys.platform == "win32" else "blocks")
    subprocess.run(
        ["rustc", "-O", "--edition=2021", "bench/voice_blocks.rs", "-o", str(exe)],
        check=True,
    )
    rows = []
    features = []

    def stream(pcm, fold, label):
        if fold not in (4, 5):
            raise ValueError("only dev/eval")
        lo = len(features)
        for end, x in blocks(pcm):
            y, h = net.run(["output_0", "output_1"], {"waveform": x})
            features.append(np.concatenate([[end / 16000.0], y[0], h[0]]).astype("f"))
        rows.append([fold, label, lo, len(features)])
        if len(rows) % 50 == 0:
            print(len(rows), len(features), flush=True)

    with subprocess.Popen(
        [str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        for row in csv.DictReader((ROOT / "index.csv").open()):
            fold = int(row["fold"])
            if fold >= 4:
                stream(
                    get(proc, ROOT / row["filename"]),
                    fold,
                    list(GROUPS).index(row["category"]),
                )
        proc.stdin.close()
        if proc.wait() != 0:
            raise ValueError("resampler failed")
    for i, (_, _, pcm) in enumerate(recordings()):
        if len(pcm) >= 80000 and i % 5 >= 3:
            stream(pcm[:80000], 1 + i % 5, 10)
    x = np.stack(features)
    rows = np.asarray(rows, dtype="i4")
    assert len(rows) == 299
    np.savez(path, x=x, rows=rows)
    print(path, x.shape, rows.shape, flush=True)


if __name__ == "__main__":
    prepare()
