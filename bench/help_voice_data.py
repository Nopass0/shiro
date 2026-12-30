"""Capture log probabilities only on synthetic input at the streaming VAD boundary."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import numpy as np

from bench.race_speech import speaker, synth
from bench.windows_help_fit import (
    BASE,
    CONTRAST,
    OUTSIDE,
    TABLE,
    challenges,
    lines,
    mixed,
)
from shira.duplex import BLOCK, Decoder, Front
from shira.hearing import Listener
from shira.ocr import session
from shira.windows_help import read

MODELS = Path("models")

# Input spelling for the foreign names in the Russian Piper voices.
ALIASES = {
    "google": "гугл",
    "gmail": "джимейл",
    "chrome": "хром",
    "windows": "виндовс",
    "excel": "эксель",
    "word": "ворд",
    "edge": "эдж",
    "inprivate": "ин прайвет",
    "firefox": "файрфокс",
    "ubuntu": "убунту",
    "libreoffice": "либр офис",
}


def speakable(q):
    for k, v in ALIASES.items():
        q = re.sub(r"\b" + k + r"\b", v, q, flags=re.IGNORECASE)
    return q if q[-1] in ".?!" else q + "?"


def phrases(split):
    if split == "detours":
        return [("", line) for line in lines(Path("data/windows_help_detours.tsv"))]
    if split == "compound":
        data = []
        for line in lines(Path("data/windows_help_stories.tsv")):
            key, s, q = line.split("\t")
            data.append((key, s + ". " + q + "?"))
        return data
    if split == "traps":
        hard = [("", q) for q in lines(CONTRAST)]
        hard += [
            ("", q)
            for key, q, omit in mixed(read(TABLE))
            if key == -1 and omit is not None
        ]
        return hard
    if split == "varied":
        cards = read(TABLE)
        rng = random.Random(7501)
        result = []
        for c in cards:
            for j in (0, 1):
                q = c.queries[2 * j + rng.randrange(2)]
                # Vary delivery and recording duration without dropping entities or modifiers.
                text = (
                    rng.choice(
                        [
                            "подскажи пожалуйста ",
                            "напомни мне ",
                            "подскажи ",
                            "пожалуйста скажи ",
                            "объясни мне ",
                            "так а ",
                            "скажи мне ",
                        ]
                    )
                    + q
                )
                result.append((c.key, text))
        return result
    if split == "train":
        pos = [(c.key, q) for c in read(TABLE) for q in c.queries]
        return pos + [("", q) for q in lines(OUTSIDE)[:36]]
    data = challenges(Path(f"data/windows_help_{split}.tsv"))
    if split == "test":
        data += [("", q) for q in lines(OUTSIDE)[36:]]
    return data


class Stream:
    def __init__(self, graph):
        from bench.letter_trace import Capture

        net = Listener(BASE, 1, with_events=False)
        if graph:
            net.asr = session(graph, 1)
        net.asr = Capture(net.asr)
        self.net = net
        self.events = []
        dec = Decoder(net, self.events.append)
        self.front = Front(
            BASE, MODELS, self.events.append, dec.consume, lambda *_: None
        )

    def process(self, pcm):
        self.events.clear()
        self.front.reset()
        self.net.asr.rows.clear()
        x = np.pad(pcm, (8192, 16000))
        for k in range(0, len(x) - BLOCK + 1, BLOCK):
            self.front.packet(x[k : k + BLOCK])
        self.front.end()
        final = [m.get("text") for m in self.events if m.get("event") == "heard"]
        if (
            len(final) == 1
            and self.net.asr.rows
            and not any(m.get("event") in ("stop", "incomplete") for m in self.events)
        ):
            return final[0], np.concatenate(self.net.asr.rows)
        return "", np.zeros((0, 35), np.float32)


def run(args):
    start = time.perf_counter()
    items = phrases(args.split)
    model = args.graph or BASE / "tone.onnx"
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    folder = args.dest / args.split / args.speaker
    folder.mkdir(exist_ok=True, parents=True)
    stream = Stream(args.graph)
    gen = speaker(args.voices, args.speaker, args.online)
    accepted = 0
    for i, (key, text) in enumerate(items):
        path = folder / f"{i:04d}.npz"
        query = speakable(text)
        rate = (1.0, 0.96, 1.05, 1.0)[i % 4]
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                if (
                    str(z["graph"]) != digest
                    or str(z["text"]) != query
                    or key != str(z["key"])
                ):
                    raise ValueError("stale voice cache")
                accepted += bool(str(z["raw"]))
            continue
        wave = synth(gen, query, rate)
        peak = max(1, abs(wave.astype(np.int32)).max())
        wave = np.rint(wave.astype(np.float32) * (15100 / peak)).astype("<i2")
        raw, rows = stream.process(wave)
        np.savez(path, graph=digest, key=key, text=query, raw=raw, rate=rate, rows=rows)
        accepted += bool(raw)
        if (i + 1) % 20 == 0 or i == 0:
            print(
                args.split,
                args.speaker,
                i + 1,
                len(items),
                accepted,
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    print("finished", len(items), accepted)
    (folder / "count.json").write_text(
        json.dumps({"total": len(items), "ready": accepted, "graph": digest}) + "\n",
        "utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "split",
        choices=[
            "train",
            "dev",
            "test",
            "transfer",
            "check",
            "traps",
            "varied",
            "audio_hold",
            "blind",
        ],
    )
    p.add_argument("speaker", choices=["denis", "dmitri", "natasha"])
    p.add_argument("--voices", type=Path, default=Path("data/raw/piper"))
    p.add_argument("--online", action="store_true")
    p.add_argument("--graph", type=Path)
    run(p.parse_args())
