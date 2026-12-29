"""Инструкция через реальный локальный T-One, без доступа к микрофону и файлам пользователя."""

import argparse
import hashlib
import json
import time
import wave
from pathlib import Path

import numpy as np

from shira.hearing import Listener
from shira.office_request import Clarify, load, plan

SAMPLES = (
    "Учебная почта. Проверь сумму по районам. Подготовь записку и черновик, если сумма больше семисот тысяч.",
    "Учебная почта. Сверь заказы и сумму. Покажи сводку. Сделай записку и черновик, если сумма больше ста тысяч.",
    "Учебная почта. Сверь объём и сумму. Составь справку без черновика.",
    "Учебная почта. Пересчитай число заявок. Не пиши ответ.",
)
SEED = 391
BASE = 419956091


def write_pcm(path, pcm):
    with path.open("xb") as raw, wave.open(raw, "wb") as sound:
        sound.setnchannels(1)
        sound.setsampwidth(2)
        sound.setframerate(16000)
        sound.writeframes(pcm.tobytes())


def goal(q, w):
    try:
        result = plan(q, BASE, w)
    except Clarify:
        return None
    result.pop("score", None)
    return result


def test_audio(base, dest):
    from scipy.signal import resample_poly

    from shira.mel_sampler import DesktopVoice

    dest.mkdir(exist_ok=False, parents=True)
    ear = Listener(base, threads=1, with_events=False)
    voice = DesktopVoice(base, threads=1)
    w = load("models")
    rows = []
    for i, text in enumerate(SAMPLES):
        seed = SEED + i
        samples = np.concatenate(
            list(voice.stream(text, mode="neutral", seed=seed))
        ).astype(np.float32)
        pcm = np.rint(np.clip(resample_poly(samples, 2, 3), -32768, 32767)).astype(
            "<i2"
        )
        file = dest / f"task-{i + 1:02}.wav"
        write_pcm(file, pcm)
        cpu = time.process_time_ns()
        q = ear.transcribe(pcm)
        cpu_ms = (time.process_time_ns() - cpu) / 1e6
        expected = goal(text, w)
        observed = goal(q, w)
        addressed = q.startswith("учебная почта ")
        entry = {
            "wav": file.name,
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            "text": text,
            "transcript": q,
            "seed": seed,
            "seconds": round(len(pcm) / 16000, 3),
            "asr_cpu_ms": round(cpu_ms, 2),
            "asr_rtf": round(cpu_ms * 16 / len(pcm), 4),
            "recognized_prefix": addressed,
            "expected": expected,
            "observed": observed,
            "goal_matches": addressed and expected is not None and expected == observed,
        }
        print(i, entry["goal_matches"], entry["asr_rtf"], q, flush=True)
        rows.append(entry)
    with (base / "tone.onnx").open("rb") as weights:
        asr_hash = hashlib.file_digest(weights, "sha256").hexdigest()
    report = {
        "asr_sha256": asr_hash,
        "mode": "Offline synthetic 16 kHz PCM, DesktopVoice → T-One → office_request, no live microphone.",
        "correct": sum(e["goal_matches"] for e in rows),
        "total": len(rows),
        "samples": rows,
    }
    with (dest / "test.json").open("x", encoding="utf8") as f:
        print(json.dumps(report, indent=2, ensure_ascii=False), file=f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    test_audio(args.base, args.out)


if __name__ == "__main__":
    main()
