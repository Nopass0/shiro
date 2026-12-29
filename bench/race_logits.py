"""Capture the independent streaming decoder's character posteriors for a controlled lab."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from shira.duplex import BLOCK, Decoder, Front
from shira.hearing import Listener
from shira.language import clean


class Tape:
    def __init__(self, orig):
        self.orig = orig
        self.rows = []

    def run(self, *args, **kwargs):
        out = self.orig.run(*args, **kwargs)
        self.rows.extend(out[0][0])
        return out


class Replay:
    def __init__(self, base=Path(".local/models"), models=Path("models")):
        self.listener = Listener(base, threads=1, with_events=False)
        self.tape = Tape(self.listener.asr)
        self.listener.asr = self.tape
        self.events = []
        self.decoder = Decoder(self.listener, self.receive)
        self.front = Front(base, models, self.receive, self.consume, lambda *_: None)
        self.splits = []

    def consume(self, job):
        if job[0] == "start":
            self.splits.append(len(self.tape.rows))
        self.decoder.consume(job)

    def receive(self, r):
        if r["event"] in ("heard", "ended", "incomplete", "stop"):
            self.events.append(r)

    def once(self, x, pre=8):
        self.front.cancel()
        self.events.clear()
        self.splits.clear()
        self.tape.rows.clear()
        data = np.pad(x, (pre * BLOCK, 30 * BLOCK + (-len(x)) % BLOCK))
        for block in data.reshape(-1, BLOCK):
            self.front.packet(block)
        text = " ".join(str(r["text"]) for r in self.events if r["event"] == "heard")
        stopped = any(r["event"] == "stop" for r in self.events)
        return (
            clean(text),
            stopped,
            len(self.splits),
            np.asarray(self.tape.rows, dtype=np.float32).reshape(-1, 35),
        )


def clips(path, count):
    if path.name == "fleurs":
        from .fleurs import recordings

        for i, (name, text, pcm) in enumerate(recordings()):
            if i >= count:
                break
            start = (i * 52711) % max(1, len(pcm) - 32000)
            yield (
                {
                    "file": name,
                    "group": "natural",
                    "text": text,
                    "speaker": "fleurs",
                    "rate": 1.0,
                },
                pcm[start : start + 32000],
            )
        return
    rec = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    for r in rec:
        file = path / r["file"]
        if (
            file.name != r["file"]
            or hashlib.sha256(file.read_bytes()).hexdigest() != r["hash"]
        ):
            raise ValueError("waveform mismatch")
        yield r, np.fromfile(file, dtype="<i2")


def run(path, count):
    p = Replay()
    path.mkdir(exist_ok=True, parents=True)
    rows = []
    data = []
    for i, (r, x) in enumerate(clips(path, count)):
        text, stopped, n, logits = p.once(x, 6 + i % 10)
        rows.append(
            [
                r["file"],
                r["group"],
                clean(r["text"]),
                text,
                int(stopped),
                n,
                len(logits),
            ]
        )
        data.append(logits)
        if i < 32 or i % 40 == 39:
            print(i, *rows[-1][1:4], int(stopped), n, flush=True)
    np.savez_compressed(
        path / "tape.npz", rows=np.array(rows), logits=np.concatenate(data)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--count", type=int, default=200)
    a = ap.parse_args()
    run(a.dir, a.count)
