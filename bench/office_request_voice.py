"""Закадровый комментарий к проверке на Windows, штатный локальный голос."""

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np

NARRATION = (
    (
        "neutral",
        "У меня две задачи. В каждой нужно сверить таблицу и подготовить записку.",
    ),
    ("focused", "А черновик нужен, только если сумма больше семисот тысяч рублей."),
    ("neutral", "После подтверждения я нахожу письма и открываю вложения."),
    ("focused", "Стоп. Сумма не сходится. Я сверила цифры и исправила ошибку."),
    ("neutral", "В обеих таблицах сверяю сумму. В первой ещё и число заказов."),
    ("neutral", "В первом случае порог пройден. Я сохранила черновик без адресата."),
    ("calm", "Во втором сумма меньше. Здесь остались только записка и книга."),
)


def commentary(folder, base, seed, lines=NARRATION, *, retakes=None):
    from scipy.signal import resample_poly

    from shira.hearing import Listener
    from shira.mel_sampler import DesktopVoice

    folder.mkdir(parents=True, exist_ok=False)
    voice = DesktopVoice(base, threads=1)
    listener = Listener(base, threads=1, with_events=False)
    log = []
    for i, (mood, words) in enumerate(lines):
        take = (retakes or {}).get(i, seed + i)
        signal = np.concatenate(list(voice.stream(words, mode=mood, seed=take)))
        clip = folder / f"{i:02}.wav"
        with wave.open(str(clip), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(voice.sample_rate)
            audio.writeframes(signal.astype("<i2").tobytes())
        recheck = resample_poly(signal.astype(np.float32), 2, 3)
        hypothesis = listener.transcribe(
            np.pad(np.rint(recheck.clip(-32768, 32767)).astype("<i2"), 3600)
        )
        entry = {
            "file": clip.name,
            "text": words,
            "mode": mood,
            "seed": take,
            "seconds": round(len(signal) / voice.sample_rate, 3),
            "local_tone": hypothesis,
            "sha256": hashlib.sha256(clip.read_bytes()).hexdigest(),
        }
        log.append(entry)
        print(i, entry["seconds"], hypothesis, flush=True)
    manifest = {"model": voice.identity, "purpose": "narration", "clips": log}
    with (folder / "manifest.json").open("x", encoding="utf8") as f:
        print(json.dumps(manifest, indent=2, ensure_ascii=False), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--seed", type=int, default=4210)
    args = p.parse_args()
    commentary(args.folder, args.base, args.seed)
