"""Только запросы для отдельной демонстрации предварительного выбора."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.office_request_audio import write_pcm
from bench.office_request_turns import chunks
from bench.office_spoken_eval import ID
from shira.hearing import Listener

SEED = 939201
OPTIONS = (
    "Таблица Север, проверь доход, при разнице покажи черновик.",
    "Таблица Май, проверь доход, при разнице покажи черновик.",
    "Таблица Весна, проверь итоги, при разнице покажи черновик.",
    "Письмо Восток, проверь доход, при разнице покажи черновик.",
    "Письмо Север, проверь возвраты, при разнице покажи черновик.",
    "Таблица Заря, проверь расходы, при разнице покажи черновик.",
    "Письмо Март, проверь доход, при разнице покажи черновик.",
    "Письмо Утро, проверь счета, при разнице покажи черновик.",
)
REPORT_SEED = 174609
REPORT_OPTIONS = (
    "Таблица Север, проверь расходы, при разнице покажи отчёт.",
    "Письмо Восток, проверь доход, при разнице покажи отчёт.",
    "Таблица Утро, проверь возвраты, при разнице покажи отчёт.",
    "Письмо Маяк, проверь выручку, при разнице покажи отчёт.",
    "Таблица Март, проверь доход, при разнице покажи отчёт.",
    "Письмо Весна, проверь расходы, при разнице покажи отчёт.",
    "Таблица Июль, проверь выручку, при разнице покажи отчёт.",
    "Письмо Апрель, проверь возвраты, при разнице покажи отчёт.",
    "Таблица Лето, проверь расходы, при разнице покажи отчёт.",
    "Письмо Утро, проверь доход, при разнице покажи отчёт.",
    "Таблица Парус, проверь выручку, при разнице покажи отчёт.",
    "Письмо Север, проверь доход, при разнице покажи отчёт.",
)


def synth(base, samples, *, report=False):
    from scipy.signal import resample_poly

    from shira.mel_sampler import DesktopVoice

    speaker = DesktopVoice(base, threads=1)
    if speaker.identity != ID:
        raise ValueError("Нужен cl15")
    seed, lines, name = (
        (REPORT_SEED, REPORT_OPTIONS, "statement")
        if report
        else (SEED, OPTIONS, "review")
    )
    samples.mkdir(exist_ok=False)
    with (samples / "phrases.jsonl").open("x", encoding="utf8") as f:
        for i, line in enumerate(lines):
            mode = ("neutral", "focused", "calm", "playful")[i % 4]
            signals = list(speaker.stream(line, mode=mode, seed=seed + i))
            raw = np.concatenate(signals)
            y = (
                np.rint(resample_poly(raw.astype(np.float32), 2, 3))
                .clip(-32768, 32767)
                .astype("<i2")
            )
            path = samples / f"{name}-{i + 1:02}.wav"
            write_pcm(path, y)
            row = {
                "seed": seed + i,
                "mode": mode,
                "text": line,
                "seconds": len(y) / 16000,
                "wav": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "sha256_pcm": hashlib.sha256(y.tobytes()).hexdigest(),
            }
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
            print(i + 1, path.stat().st_size, flush=True)


def listen(base, samples, *, report=False):
    net = Listener(base, threads=1, with_events=False)
    lines = (samples / "phrases.jsonl").read_text("utf8").splitlines()
    seed, options, name = (
        (REPORT_SEED, REPORT_OPTIONS, "statement")
        if report
        else (SEED, OPTIONS, "review")
    )
    for i, (text, example) in enumerate(zip(options, lines, strict=True)):
        row = json.loads(example)
        expected = f"{name}-{i + 1:02}.wav"
        raw = (samples / expected).read_bytes()
        if (
            row["text"] != text
            or row["seed"] != seed + i
            or row["wav"] != expected
            or hashlib.sha256(raw).hexdigest() != row["sha256"]
            or hashlib.sha256(raw[44:]).hexdigest() != row["sha256_pcm"]
        ):
            raise ValueError("Подмена примера")
        heard, ms = chunks(base, net, np.frombuffer(raw[44:], "<i2"))
        decoded = [s["text"] for s in heard if s["event"] == "heard"]
        expected_text = text.lower().replace(",", "").rstrip(".")
        if report:
            expected_text = expected_text.replace("ё", "е")
        correct = decoded == [expected_text]
        print(i + 1, len(raw), correct, decoded, round(ms), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["synth", "listen"])
    p.add_argument("base", type=Path)
    p.add_argument("samples", type=Path)
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    (synth if a.stage == "synth" else listen)(a.base, a.samples, report=a.report)
