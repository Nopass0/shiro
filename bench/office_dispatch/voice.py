"""Учебные реплики собственной Ши́ро cl15. Работа без микрофона и внешней генерации."""

from __future__ import annotations

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np

from bench.office_request_audio import write_pcm
from bench.office_spoken_eval import ID
from shira.hearing import Listener

SAMPLES = (
    (
        "returns",
        "neutral",
        "Проверь возвраты по заявке сорок два. Сделай сводку и черновик.",
    ),
    (
        "goods",
        "neutral",
        "Проверь поставки по заявке шестьдесят три. Сделай только сводку.",
    ),
    ("lost", "focused", "Повторю. Карточка осталась на месте."),
    ("repair", "focused", "Не туда. Сейчас исправлю."),
    ("stop", "calm", "Сумма отличается. Давай проверим."),
    ("ready", "neutral", "Готово. Файлы сохранила."),
)
FIXTURES = Path("bench/fixtures/dispatch")


def generate(base, dest, seed):
    from scipy.signal import resample_poly

    from shira.mel_sampler import DesktopVoice

    dest.mkdir(exist_ok=False, parents=True)
    speaker = DesktopVoice(base, threads=1)
    if speaker.identity != ID or speaker.sample_rate != 24000:
        raise ValueError("Нужна исходная версия cl15")
    ear = Listener(base, threads=1, with_events=False)
    clips = []
    for index, (action, mode, text) in enumerate(SAMPLES):
        # Для двух входов разные реализации синтеза выбраны по полной
        # расшифровке пакетов VAD. Остальные ответы относятся ко второму набору.
        number = seed if index == 0 else seed - 41 + index
        pcm = np.concatenate(list(speaker.stream(text, mode=mode, seed=number)))
        sig = np.rint(resample_poly(pcm.astype("f"), 2, 3).clip(-32768, 32767)).astype(
            "<i2"
        )
        file = dest / (action + ".wav")
        write_pcm(file, sig)
        heard = ear.transcribe(np.pad(sig, 3600))
        print(action, round(len(sig) / 16000, 2), heard, flush=True)
        clips.append(
            {
                "name": action,
                "seed": number,
                "mode": mode,
                "text": text,
                "heard": heard,
                "samples": len(sig),
                "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            }
        )
    (dest / "voice.json").write_text(
        json.dumps({"model": ID, "clips": clips}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf8",
    )


def samples(action, folder=FIXTURES):
    data = json.loads((folder / "voice.json").read_bytes())
    matches = [row for row in data["clips"] if row["name"] == action]
    if (
        data.get("model") != ID
        or len(matches) != 1
        or action not in {t[0] for t in SAMPLES}
    ):
        raise ValueError("Неизвестная озвучка")
    row = matches[0]
    path = folder / (action + ".wav")
    if path.is_symlink() or not 44 < path.stat().st_size <= 350000:
        raise ValueError("Неверный файл озвучки")
    raw = path.read_bytes()
    with wave.open(str(path), "rb") as f:
        if (
            hashlib.sha256(raw).hexdigest() != row["sha256"]
            or f.getparams()[:4] != (1, 2, 16000, row["samples"])
            or raw[36:40] != b"data"
            or len(raw) != 44 + row["samples"] * 2
        ):
            raise ValueError("Подмена реплики")
        return np.frombuffer(raw[44:], dtype="<i2")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--seed", default=2196628, type=int)
    a = p.parse_args()
    generate(a.base, a.folder, a.seed)
