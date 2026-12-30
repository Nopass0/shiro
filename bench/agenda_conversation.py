"""Spoken name collision, second turn and customer interruption for the native client."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.phrase_assets import fingerprint
from bench.race_speech import SPEAKERS, speaker, synth


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--piper", type=Path, default=Path("runs/agenda-piper"))
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--speaker", choices=["denis", "dmitri", "natasha"], default="denis")
    p.add_argument("--online", action="store_true")
    p.add_argument("--extended", action="store_true", help="Test two non-bank phrases")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    a.piper.mkdir(exist_ok=True, parents=True)
    manifest = fingerprint(a.base)
    key = a.speaker
    voice = speaker(a.piper, key, a.online)
    # No model sees the transcript as a hint. State is inferred from the audio.
    sequences = {
        "first": [
            (1152, "Напиши подтверждение встречи по проекту Родник."),
            (6528, "Первый вариант."),
            (9408, "Прочитай черновик."),
        ],
        "next": [(0, "Сделай короче."), (3808, "Прочитай черновик.")],
    }
    if a.extended:
        sequences["next"] = [
            (0, "Сожми до одной фразы."),
            (4376, "Озвучь этот черновик."),
        ]
    output = {}
    for tag, items in sequences.items():
        x = np.zeros(16000 * (15 if tag == "first" else 13), "<i2")
        details = []
        prev = 0
        for ms, q in items:
            signal = synth(voice, q)
            delay = np.where(np.abs(signal.astype("i")) >= 256)[0]
            start = 16 * ms
            end = start + len(signal)
            assert end <= len(x) and start >= prev
            x[start:end] = signal
            details.append(
                {
                    "text": q,
                    "start_ms": (start + int(delay[0])) / 16,
                    "end_ms": (start + int(delay[-1])) / 16,
                    "packet_ms": ms,
                }
            )
            prev = end
        (a.out / f"{tag}.pcm").write_bytes(x.tobytes())
        output[tag] = {
            "items": details,
            "sha256": hashlib.sha256(x.tobytes()).hexdigest(),
        }
    report = {
        "assets": manifest,
        "speaker": key,
        "inputs": SPEAKERS[key],
        "stimuli": output,
    }
    (a.out / "stimulus.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
