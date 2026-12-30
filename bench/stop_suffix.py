"""Diagnostic speech only. Ruslan corpus CC BY-NC-SA 4.0; see docs/stop.md.

The cached stimuli are never shipped or used for fitting a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.brake_memory import samples
from bench.duplex import onset
from bench.race_speech import REVISION, synth
from bench.stop_continuation import prompts

PINS = {
    "onnx": "0e1ca670683224328d07a6b28d45295dd00de18f50d4b94b62882b8e39681ffa",
    "onnx.json": "430d08ebafe33b6d187a7d7918517b9ab410534230d426db94452b32ebb13de1",
}


def create(directory, online):
    from piper.config import PiperConfig
    from piper.voice import PiperVoice

    from scripts.get_vision import download
    from shira.ocr import session

    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for ext, pin in PINS.items():
        file = directory / ("ru_RU-ruslan-medium." + ext)
        if online:
            download(
                f"https://huggingface.co/rhasspy/piper-voices/resolve/{REVISION}/ru/ru_RU/ruslan/medium/{file.name}",
                file,
                pin,
            )
        if hashlib.sha256(file.read_bytes()).hexdigest() != pin:
            raise ValueError("unexpected synthesis resource")
        files.append(file)
    cfg = PiperConfig.from_dict(json.loads(files[1].read_text(encoding="utf-8")))
    net = PiperVoice(session=session(files[0], 1), config=cfg)
    seen = set()
    rows = []
    for n, (kind, label, phrase, rate) in enumerate(prompts()):
        pcm = synth(net, phrase, rate, noise=0.21)
        sha = hashlib.sha256(pcm.tobytes()).hexdigest()
        if sha in seen:
            raise ValueError("duplicate signal")
        name = f"{n:03d}.npy"
        np.save(directory / name, pcm, allow_pickle=False)
        rows.append(
            {
                "label": int(label),
                "kind": kind,
                "rate": rate,
                "name": name,
                "sha256": sha,
            }
        )
        seen.add(sha)
        if n % 40 == 0:
            print(n, len(pcm), flush=True)
    (directory / "index.json").write_text(
        json.dumps(rows, indent=1) + "\n", encoding="utf8"
    )
    print("done", len(rows))


def clips(folder):
    for row, x in samples(folder):
        yield (
            row["kind"],
            bool(row["label"]),
            5120 + onset(x),
            np.pad(x, (5120, 8192 + (-len(x)) % 512)),
            None,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--online", action="store_true")
    a = p.parse_args()
    create(a.directory, a.online)
