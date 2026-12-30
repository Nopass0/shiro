"""Короткие запросы к локальному списку. Только вымышленные названия."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.office_request_audio import write_pcm
from bench.office_request_turns import chunks
from bench.office_spoken_eval import ID
from shira.hearing import Listener

SEED = 902031
COMMANDS = (
    "Выбери таблицу Смена, сверь поставки и выручку.",
    "Выбери письмо Отчёт, сверь возвраты.",
    "Выбери таблицу Склад, сверь доход.",
    "Выбери таблицу Заря, сверь поставки.",
    "Выбери таблицу Смена и сверь выручку.",
    "Выбери письмо Отчёт и сверь возвраты.",
    "Выбери таблицу Склад и сверь доход.",
    "Выбери таблицу Заря и сверь поставки.",
    "Выбери письмо Отчёт и проверь возвраты.",
    "Выбери письмо Отчёт и пересчитай возвраты.",
    "Выбери письмо Отчёт, проверь возвраты.",
    "Выбери таблицу Склад, проверь доход.",
    "Выбери таблицу Склад и пересчитай доход.",
    "Выбери таблицу Смена, проверь поставки и выручку.",
    "Выбери письмо Смена и проверь возвраты.",
    "Выбери письмо Смена и проверь счета.",
    "Выбери письмо Смена и сверь счета.",
    "Выбери письмо Смена и сверь оплату.",
    "Выбери письмо Смена, проверь оплату.",
    "Выбери письмо Смена и пересчитай возвраты.",
)


def generate(base, output, start):
    from scipy.signal import resample_poly

    from shira.mel_sampler import DesktopVoice

    speaker = DesktopVoice(base, threads=1)
    ear = Listener(base, threads=1, with_events=False)
    if speaker.identity != ID:
        raise ValueError("Требуется локальный cl15")
    output.mkdir(exist_ok=False, parents=True)
    entries = []
    for i, sentence in enumerate(COMMANDS[start:], start):
        mode = ("neutral", "focused", "calm", "playful")[i % 4]
        samples = np.concatenate(
            list(speaker.stream(sentence, mode=mode, seed=SEED + i))
        )
        pcm = (
            np.rint(resample_poly(samples.astype(np.float32), 2, 3))
            .clip(-32768, 32767)
            .astype("<i2")
        )
        path = output / f"folder-{i + 1:02}.wav"
        write_pcm(path, pcm)
        events, _ = chunks(base, ear, pcm)
        turns = [m["text"] for m in events if m["event"] == "heard"]
        entry = {
            "text": sentence,
            "seed": SEED + i,
            "mode": mode,
            "wav": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "sha256_pcm": hashlib.sha256(pcm.tobytes()).hexdigest(),
            "seconds": len(pcm) / 16000,
            "transcript": turns,
        }
        entries.append(entry)
        print(i + 1, path.stat().st_size, turns, flush=True)
    data = {
        "source": "cl15, c79f8de, one CPU thread, no microphone, invented test commands",
        "identity": ID,
        "samples": entries,
    }
    with (output / "metadata.json").open("x", encoding="utf8") as f:
        print(json.dumps(data, indent=2, ensure_ascii=False), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=0, choices=range(len(COMMANDS)))
    args = p.parse_args()
    generate(args.base, args.out, args.start)
