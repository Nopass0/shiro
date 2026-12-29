"""Generate *input* for the Russian race demo using independent Piper voices.

Install piper-tts==1.5.0 only for this lab. No voice model or player dependency
is installed in Shiro. Denis and Dmitri use CC0 datasets. Natasha is derived from SOVA-TTS, CC BY 4.0.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from shira.ocr import session

REVISION = "b35e8d70c72a6e090b48d2886a80bce91d8a9593"
SPEAKERS = {
    "natasha": (
        "e8b6fda373e043e0e45d806c92eb782aec3b92e7c04633f44eecde6cd9538b7e",
        "f3d579337ceba34873c7ef473c522eb83d00587e09863b7991afdc886846e64c",
    ),
    "denis": (
        "879bc365cb14d1380e3f5ed6044162ccf54c99f6161871569b7f830aec3ce841",
        "5891b94580ae739a8cdc5d17591db6800333f85164d13599aca893883d99b9eb",
    ),
    "dmitri": (
        "9ed9941bac7373f2ec1be36627e0e71a349a59ca5522d4363fd50701db05193a",
        "c3741c9c1558fc38e902fd80d39155c32a7d019d7d17e3a43eac66b7bd3fbe09",
    ),
}
ASK = (
    "Какой цвет?",
    "Сколько осталось?",
    "Какой сейчас цвет?",
    "Какого цвета ворота?",
    "Куда бежишь?",
    "Сколько ещё ворот?",
    "Сколько прыжков?",
    "Какие ворота?",
    "Сколько ворот осталось?",
    "Как успехи?",
    "Сколько ещё?",
    "Какие сейчас ворота?",
    "Сколько осталось ворот?",
    "Сколько раз прыгнула?",
    "Далеко ещё?",
    "Куда сейчас?",
)
ORDERS = (
    "Чередуй цвета.",
    "Поменяй цвет.",
    "Другой цвет.",
    "Теперь янтарные.",
    "Дальше бирюзовые.",
    "Оставь цвет.",
    "Смени цвет.",
    "Меняй цвета.",
    "Чередуй ворота.",
    "По очереди.",
    "Дальше янтарные.",
    "Теперь бирюзовые.",
    "Смени ворота.",
    "Один цвет.",
    "Выбери янтарные.",
    "Оставь этот цвет.",
)
NEAR = (
    "Какой отец?",
    "Какой совет?",
    "Какой ответ?",
    "Какой текст?",
    "Другой совет.",
    "Поменяй билет.",
    "Смени свет.",
    "Сколько осталось денег?",
    "Не меняй цвет.",
    "Не чередуй цвета.",
    "Не выбирай янтарные.",
    "Не надо менять цвет.",
    "Чередуй цветы.",
    "Куда спешишь?",
    "Далеко идти?",
    "Я люблю бирюзовые ворота.",
    "Мой свет.",
    "Поменяй ответ.",
    "Какой сейчас свет?",
    "Мне нравится твой цвет.",
    "Возьми билет.",
    "Какой цвет у дома?",
    "Сколько осталось до дома?",
    "Сколько ещё времени?",
    "Другое дело.",
    "Выбери другую тему.",
    "Сколько крючков?",
    "Один совет.",
    "Оставь всё.",
    "Какие ещё ворота?",
    "Янтарные бусы.",
    "Теперь перерыв.",
    "Дальше по списку.",
    "Куда бежит собака?",
    "Расскажи про цветы.",
    "А как у тебя дела?",
    "Меняй счета.",
    "Поставь свет.",
    "Мой ответ.",
    "Я не понимаю.",
    "Не меняй.",
    "Смените.",
    "Чередой цвета.",
    "Продолжай рассказ.",
)
OTHER = (
    "Что слышишь?",
    "Кто ты?",
    "Что за звук?",
    "Стой!",
    "Не надо.",
    "Замри!",
    "Привет!",
    "Продолжай.",
    "Остановись!",
    "Хватит!",
    "Стоп!",
    "Пауза.",
    "Расскажи о себе.",
    "Что ты умеешь?",
    "Запусти слалом.",
    "Который час?",
    "Стоп, остановись.",
    "Тише.",
    "Громче.",
    "Постой.",
    "Чем занята?",
    "Как настроение?",
    "У тебя получится!",
    "Привет, как дела?",
)


def key_q(t):
    return t.rstrip("!?.").lower().replace("ё", "е")


def speaker(directory, key, online):
    from piper.config import PiperConfig
    from piper.voice import PiperVoice

    paths = []
    for suffix, pin in zip((".onnx", ".onnx.json"), SPEAKERS[key], strict=True):
        file = f"ru_RU-{key}-medium{suffix}"
        p = directory / file
        if online:
            from scripts.get_vision import download

            url = f"https://huggingface.co/rhasspy/piper-voices/resolve/{REVISION}/ru/ru_RU/{key}/medium/{file}"
            download(url, p, pin)
        if hashlib.sha256(p.read_bytes()).hexdigest() != pin:
            raise ValueError(file)
        paths.append(p)
    cfg = PiperConfig.from_dict(json.loads(paths[1].read_text(encoding="utf-8")))
    return PiperVoice(session=session(paths[0], 1), config=cfg)


def synth(net, req, length=1.0, noise=0.0):
    from piper.config import SynthesisConfig
    from scipy.signal import resample_poly

    config = SynthesisConfig(
        length_scale=length, noise_scale=noise, noise_w_scale=noise * 0.65
    )
    x = np.concatenate([p.audio_float_array for p in net.synthesize(req, config)])
    if not (net.config.sample_rate == 22050 and len(x) and np.isfinite(x).all()):
        raise ValueError("invalid Piper waveform")
    x = resample_poly(x, 320, 441)
    peak = np.abs(x).max()
    return np.rint(x * (22000 / max(0.03, peak))).astype("<i2")


def generate(dest, key, net, tempos):
    folder = dest / key
    folder.mkdir(exist_ok=True, parents=True)
    items = []
    for rep, rate in enumerate(tempos):
        for name, lines in [
            ("ask", ASK),
            ("order", ORDERS),
            ("near", NEAR),
            ("other", OTHER),
        ]:
            for i, q in enumerate(lines):
                x = synth(net, q, rate)
                p = folder / f"{rep}-{name}-{i}.pcm"
                x.tofile(p)
                items.append(
                    {
                        "file": p.name,
                        "text": q,
                        "group": name,
                        "speaker": key,
                        "rate": rate,
                        "ms": len(x) / 16,
                        "hash": hashlib.sha256(x.tobytes()).hexdigest(),
                    }
                )
                if len(items) % 25 == 0:
                    print(key, len(items), q, len(x) // 16, flush=True)
    (folder / "manifest.json").write_text(
        json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, default=Path("data/raw/piper"))
    ap.add_argument("--out", type=Path, default=Path("runs/race-speech"))
    ap.add_argument("--speaker", choices=tuple(SPEAKERS), default="denis")
    ap.add_argument("--tempos", type=float, nargs="+", default=[1.0, 0.87, 1.15])
    ap.add_argument("--online", action="store_true")
    a = ap.parse_args()
    generate(a.out, a.speaker, speaker(a.models, a.speaker, a.online), a.tempos)
