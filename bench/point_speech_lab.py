"""A predeclared 12-turn WinForms search. Only uses public, invented examples."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from bench.race_speech import speaker, synth

TRIALS = (
    ("Покажи тему письма.", 3),
    ("Где корзина?", 2),
    ("Найди историю версий.", 0),
    ("Покажи настройки почты.", 6),
    ("Где общий доступ?", 1),
    ("Найди каталог.", 8),
    ("Где условия оплаты?", 5),
    ("Покажи таблицы.", 7),
    ("Найди выписку.", -1),  # Exact duplicate.
    ("Где выписка?", -1),
    ("Покажи цвет заливки.", -1),  # Absent from the display.
    ("Нажми каталог.", -1),  # Never a click.
)


def generate(out, voices, online):
    out.mkdir(parents=True, exist_ok=True)
    voice = speaker(voices, "dmitri", online)
    rows = []
    for n, (text, target) in enumerate(TRIALS):
        pcm = synth(voice, text, 1.0)
        x = np.pad(pcm, (8192, 16384))
        data = x[: len(x) // 512 * 512].astype("<i2").tobytes()
        (out / f"audio-{n}.pcm").write_bytes(data)
        with wave.open(str(out / f"audio-{n}.wav"), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            f.writeframes(data)
        rows.append(
            {
                "voice": "dmitri",
                "text": text,
                "gold": target,
                "samples": len(pcm),
                "total": len(data) // 2,
            }
        )
    (out / "script.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("staging/point"))
    p.add_argument("--voices", type=Path, default=Path("data/raw/piper"))
    p.add_argument("--online", action="store_true")
    a = p.parse_args()
    generate(a.out, a.voices, a.online)
