"""Пропустить известные контрольные записи через тот же VAD и Decoder, что и микрофон."""

import argparse
import hashlib
import json
import time
import wave
from pathlib import Path

import numpy as np

from bench.office_request_audio import SAMPLES, goal
from shira.duplex import BLOCK, Decoder, Front
from shira.hearing import Listener
from shira.office_request import load


def chunks(base, listener, pcm):
    frames = []
    index = 0

    def notify(packet):
        if packet["event"] in ("voicing", "heard", "stop", "incomplete", "ended"):
            frames.append({**packet, "offset_ms": index * 32})

    decoder = Decoder(listener, notify)
    front = Front(base, Path("models"), notify, decoder.consume, lambda *_: None)
    padded = np.pad(pcm, (8 * BLOCK, (-len(pcm)) % BLOCK + 36 * BLOCK))
    cpu = time.process_time_ns()
    for index, block in enumerate(padded.reshape(-1, BLOCK), 1):
        front.packet(block)
    front.end()
    return frames, round((time.process_time_ns() - cpu) / 1e6, 2)


def inspect(base, directory):
    ear = Listener(base, threads=1, with_events=False)
    w = load("models")
    inputs = json.loads((directory / "test.json").read_text("utf8"))
    data = []
    for i, text in enumerate(SAMPLES):
        file = directory / f"task-{i + 1:02}.wav"
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if (
            digest != inputs["samples"][i]["sha256"]
            or text != inputs["samples"][i]["text"]
        ):
            raise ValueError("Контрольная запись изменилась")
        with wave.open(str(file), "rb") as f:
            if (
                f.getframerate() != 16000
                or f.getnchannels() != 1
                or f.getsampwidth() != 2
                or f.getnframes() > 320000
            ):
                raise ValueError("Требуется монофонический PCM16")
            pcm = np.frombuffer(f.readframes(f.getnframes()), "<i2")
        events, ms = chunks(base, ear, pcm)
        heard = [e["text"] for e in events if e["event"] == "heard"]
        expected = goal(text, w)
        phrase = " ".join(heard)
        full = (
            phrase.startswith("учебная почта ")
            and expected is not None
            and goal(phrase, w) == expected
        )
        exact = full and len(heard) == 1
        print(i + 1, exact, full, heard, flush=True)
        data.append(
            {
                "sha256": digest,
                "events": events,
                "cpu_ms": ms,
                "one_turn": exact,
                "joined": full,
            }
        )
    return {
        "samples": data,
        "correct": sum(d["one_turn"] for d in data),
        "joined": sum(d["joined"] for d in data),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("samples", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = inspect(args.base, args.samples)
    with args.out.open("x", encoding="utf8") as f:
        print(json.dumps(result, indent=2, ensure_ascii=False), file=f)


if __name__ == "__main__":
    main()
