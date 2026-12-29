"""Play long, unpunctuated Russian phrases through a fixed Windows package."""

import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np

from shira.mel_sampler import DesktopVoice

TEXTS = {
    "puzzle": (
        "curious",
        "Как ты думаешь получится ли у нас собрать все части этого большого пазла без исходной фотографии если сначала выбрать только детали с ровными краями?",
    ),
    "files": (
        "focused",
        "Я сверила обе таблицы и нашла расхождение в одной строке хотя общие суммы совпали. Хочешь покажу тебе эту строку в отчёте?",
    ),
    "joke": (
        "playful",
        "Погоди пока я разбиралась с папками на рабочем столе ты успел поставить новый рекорд в слаломе! Попробуешь ещё раз?",
    ),
}


def render(base, out, selected):
    model = DesktopVoice(base, threads=2)
    if not model.boundaries:
        raise ValueError("Missing boundary head")
    out.mkdir(exist_ok=True, parents=True)
    report = []
    for name in selected:
        style, text = TEXTS[name]
        for enabled in (False, True):
            voice = DesktopVoice(base, threads=2, boundaries=enabled)
            src = f"{name}-{'new' if enabled else 'old'}"
            pieces = []
            original = voice.synth._condition

            def capture(value, kind, stop, *, call=original, parts=pieces):
                parts.append(value)
                return call(value, kind, stop)

            voice.synth._condition = capture
            times = []
            chunks = []
            start = time.perf_counter()
            for block in voice.stream(text, style=style):
                chunks.append(block)
                times.append(time.perf_counter() - start)
            y = np.concatenate(chunks)
            if not np.isfinite(y).all() or not len(y):
                raise ValueError("invalid sound")
            pcm = (y.clip(-1, 1) * 32767).round().astype("<i2")
            with wave.open(str(out / (src + ".wav")), "wb") as wav:
                wav.setparams((1, 2, voice.sample_rate, 0, "NONE", "not compressed"))
                wav.writeframes(pcm.tobytes())
            row = {
                "source": src,
                "first_ms": round(times[0] * 1000, 3),
                "rtf": round(times[-1] * voice.sample_rate / len(y), 4),
                "len_ms": len(y) / 24,
                "parts": pieces,
                "input": text,
                "style": style,
            }
            report.append(row)
            print(row, flush=True)
    (out / "timings.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--only", nargs="+", choices=TEXTS, default=list(TEXTS))
    a = p.parse_args()
    render(a.base, a.out, a.only)
