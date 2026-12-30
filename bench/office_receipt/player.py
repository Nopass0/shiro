"""Сравнение живых реплик клиента с транскрипцией T-One и временем подачи звука."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from shira.hearing import Listener

from .bundle import digest, read, require, verify

RATE = 24000
BLOCK = RATE // 100


def normalize(text):
    return " ".join(re.findall("[а-я]+", text.casefold().replace("ё", "е")))


def onset(samples):
    """Начало двух подряд блоков по 10 мс со среднеквадратичным уровнем > −40 дБFS."""
    frames = samples.astype("f").reshape(-1, BLOCK) / 32768
    active = np.mean(frames**2, axis=1) > 1e-4
    positions = np.flatnonzero(active[:-1] & active[1:])
    require(positions.size > 0, "Нет устойчивого звука")
    return int(positions[0]) * 10


def evaluate(folder, model, clip=None):
    saved = json.loads(read(folder / "verified.json"))
    require(saved == verify(folder, saved["seed"]), "Изменился учебный сеанс")
    recognizer = Listener(model, threads=1, with_events=False)
    report = {
        "asr_sha256": digest((model / "tone.onnx").read_bytes()),
        "session": saved,
        "speech": [],
    }
    spans = []
    events = json.loads(read(folder / "route.json"))["events"]
    for event in events:
        if event["kind"] != "spoken":
            continue
        cue = event["detail"]
        raw = read(folder / "voice" / (cue["stage"] + ".pcm"))
        require(digest(raw) == cue["sha256"], "Изменён звук")
        samples = np.frombuffer(raw, dtype="<i2")
        first = round(cue["callback_ms"] + onset(samples), 2)
        pcm = np.rint(resample_poly(samples.astype("f"), 2, 3)).clip(-32768, 32767)
        transcript = recognizer.transcribe(np.pad(pcm.astype("<i2"), 3600))
        report["speech"].append(
            {
                "stage": cue["stage"],
                "phrase": cue["text"],
                "heard": transcript,
                "equal": normalize(transcript) == normalize(cue["text"]),
                "first_rms_above_minus40_ms": first,
            }
        )
        spans.append(raw)
    if clip:
        with wave.open(str(clip), "wb") as out:
            out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            out.writeframes(bytes(2 * (RATE * 3 // 10)).join(spans))
    for field, rows in [
        ("first_packet_ms", saved["voice"]),
        ("first_callback_ms", saved["voice"]),
        ("first_rms_above_minus40_ms", report["speech"]),
    ]:
        values = [r[field] for r in rows]
        report[field] = {
            "min": min(values),
            "median": round(statistics.median(values), 3),
            "max": max(values),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, default=Path(".local/models"))
    parser.add_argument("--clip", type=Path)
    args = parser.parse_args()
    report = evaluate(args.folder, args.model, args.clip)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
