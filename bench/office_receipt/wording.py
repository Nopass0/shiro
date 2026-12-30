"""Сопоставление вариантов короткого сообщения о проверке чисел, один голос cl15."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from shira.hearing import Listener
from shira.mel_sampler import DesktopVoice

from .bundle import digest
from .feedback import pack
from .player import normalize, onset

TEXTS = (
    "Суммы в отчёте совпали.",
    "В отчёте суммы совпали.",
    "Проверка сумм прошла.",
    "Все суммы совпали.",
    "Суммы совпали.",
    "Я сверила суммы. Всё сходится.",
    "Все суммы сошлись.",
    "Суммы верны.",
    "Суммы в отчёте верны.",
    "В отчёте суммы верны.",
)

DEV = [(68174, "neutral", 0.95), (55236, "neutral", 1.0), (825848, "neutral", 1.05)]
CHECK = [
    (k + i, mood, speed)
    for k, speed in [
        (40191, 0.96),
        (71282, 1.0),
        (94612, 1.04),
    ]
    for i, mood in enumerate(["neutral", "playful", "serious", "calm"])
] + [(None, "neutral", 1.0)]


def trial(speaker, ears, text, seed, style, rate, save=False):
    out = list(speaker.stream(text, style=style, rate=rate, mode="auto", seed=seed))
    buf = np.concatenate(out).astype("<i2")
    if save:
        pack(buf, save)
    sample = np.rint(resample_poly(buf.astype("f"), 2, 3)).clip(-32768, 32767)
    replies = [ear.transcribe(np.pad(sample.astype("<i2"), 3600)) for ear in ears]
    return {
        "duration_ms": round(len(buf) / 24.0),
        "sha256": digest(buf.tobytes()),
        "onset_ms": onset(np.pad(buf, (0, -len(buf) % 240))),
        "heard": replies,
        "equal": [normalize(text) == normalize(r) for r in replies],
    }


def run(models, asr, clip=None):
    speaker = DesktopVoice(models, threads=1)
    ears = [Listener(p, threads=1, with_events=False) for p in asr]
    report = {
        "voice": speaker.identity,
        "recognizers": [digest((p / "tone.onnx").read_bytes()) for p in asr],
        "texts": TEXTS,
        "dev": DEV,
        "test": CHECK,
        "groups": [],
    }
    finalists = [0]
    for phase, cases, choices, listeners in (
        ("dev", DEV, range(len(TEXTS)), ears[:1]),
        ("test", CHECK, finalists, ears),
    ):
        for index in choices:
            rows = [
                trial(
                    speaker,
                    listeners,
                    TEXTS[index],
                    *case,
                    save=clip / f"{index}.wav" if clip and case[0] is None else False,
                )
                for case in cases
            ]
            correct = np.array([r["equal"] for r in rows]).sum(axis=0).tolist()
            print(phase, index, correct, "/", len(cases), TEXTS[index], flush=True)
            report["groups"].append(
                {"phase": phase, "index": index, "correct": correct, "rows": rows}
            )
            if phase == "dev" and index and correct[0] == len(DEV):
                finalists.append(index)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--asr", type=Path, action="append", required=True)
    parser.add_argument("--clip", type=Path)
    args = parser.parse_args()
    result = run(args.models, args.asr, args.clip)
    args.report.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
