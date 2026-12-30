"""Build synthetic near-end speaker fixtures and an optional real CC BY stop signal.

This does not script a single player decision, caption or reply. The only
scheduled signals are what the user would say to an open microphone.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from bench.race_speech import speaker, synth
from bench.room import onset

CHAT = {
    "voiceart": [
        (544, "Не могу придумать, что нарисовать."),
        (5632, "А можно что-то проще?"),
        (13312, "Предложи другой вариант."),
    ],
    "voicepitch": [
        (544, "Я волнуюсь перед выступлением."),
        (5632, "А если я всё забуду?"),
        (14080, "Почему именно так?"),
    ],
    "voicework": [
        (544, "Не могу заставить себя начать работу."),
        (5632, "Давай без советов."),
        (12288, "Спасибо, что выслушала."),
    ],
    # A second question follows an interruption. Only the PCM enters the client.
    "recalltime": [
        (544, "Встреча с Анной в пять."),
        (5632, "Нет, в восемь."),
        (11904, "Во сколько встреча с Анной?"),
    ],
    "recallmove": [
        (544, "Встреча с Анной в пять."),
        (5632, "Встречу с Анной перенесли на шесть."),
        (11904, "Во сколько встреча с Анной?"),
    ],
    "recallpet": [
        (544, "Моего кота зовут Барсик."),
        (5632, "Мою собаку зовут Лада."),
        (11904, "Как зовут моего кота?"),
    ],
    "lockhelp": [(544, "Я отхожу от ноутбука, как заблокировать экран?")],
    "deskhelp": [(544, "Какие кнопки переключают рабочие столы?")],
    "cliphelp": [(544, "Как посмотреть историю буфера обмена?")],
    "freezehelp": [(544, "Как закрепить верхнюю строку в экселе?")],
    "inboxhelp": [(544, "Как в почте гугла найти письма с вложениями?")],
    "movehelp": [
        (544, "Ноутбук уже показывает большой рабочий стол на двух мониторах, но тачпад еле живой. Как мне с клавиатуры перекинуть открытый чертёж на соседний экран справа?")
    ],
    "folderhelp": [
        (544, "Мне надо быстро глянуть вес папки с резервными копиями перед переносом на флешку. Как с клавиатуры вызвать свойства этой папки в Проводнике?")
    ],
    "clarifydoc": [
        (544, "Какой бюджет проекта Сокол?"),
        (7936, "Второй вариант."),
    ],
    "document": [
        (544, "Какой бюджет проекта Сокол?"),
        (7936, "Сколько потратили на проект Сокол?"),
    ],
    "caption": [(544, "Как написать короткое поздравление для лучшего друга?")],
    "interrupt": [
        (544, "Расскажи мне забавную историю про двух котят и клубок."),
        (7936, "Сколько будет тридцать семь плюс восемнадцать?"),
    ],
}

CASES = {
    "sum": [
        (544, "Сколько будет тридцать семь плюс восемнадцать?"),
        (8880, "Сколько осталось?"),
    ],
    "name": [(528, "Придумай название для команды."), (8800, "Сколько прыжков?")],
    "story": [(528, "Придумай сказку про лису."), (7872, "Какой цвет?")],
    "turn": [(528, "Научи меня проходить повороты."), (8272, "Сколько ещё ворот?")],
    "thought": [(512, "Почему небо голубое?"), (9056, "Сколько осталось?")],
    "plan": [(512, "Как лучше проходить повороты?"), (8752, "Сколько прыжков?")],
    "race": [(624, "Какой цвет?"), (3232, "По очереди."), (6224, "Сколько осталось?")],
    "stop": [(752, "Смени цвет."), (3856, "Сколько прыжков?"), (6128, "00.pcm")],
    "talk": [
        (736, "Что ты умеешь?"),
        (3600, "Как успехи?"),
        (6992, "Сколько ещё ворот?"),
    ],
    "ears": [(888, "10.pcm"), (2880, "Что слышишь?"), (6432, "Какие ворота?")],
}


def run(folder, models, online=False, name="denis", rate=1.0, chat=False):
    from hashlib import sha256

    net = speaker(models, name, online)
    folder.mkdir(exist_ok=True, parents=True)
    for key, items in (CHAT if chat else CASES).items():
        t_ms = 17664 if key.startswith(("recall", "voice")) else 14336 if key != "stop" else 9152
        mic = np.zeros(16 * t_ms, "<i2")
        marks = []
        for ms, text in items:
            if text.endswith(".pcm"):
                x = np.fromfile(Path("runs/listening") / text, dtype="<i2")
                if text == "10.pcm":
                    from scipy.signal import resample_poly

                    assert len(x) == 44100 * 5
                    x = (
                        resample_poly(x[:44100].astype(np.float32), 160, 441)
                        .round()
                        .astype("<i2")
                    )
                assert len(x) == 16000
            else:
                x = synth(net, text, rate)
            level = max(int(np.abs(x.astype(np.int32)).max()), 1)
            a = x.astype(np.float32) * 15100 / level
            if mic[16 * ms : 16 * ms + len(x)].any():
                raise ValueError("overlapping prompts")
            mic[16 * ms : 16 * ms + len(x)] = a.round().astype("<i2")
            marks.append(
                {
                    "text": text,
                    "t_ms": ms,
                    "onset_ms": ms + onset(x) / 16,
                    "len_ms": len(x) / 16,
                }
            )
        path = folder / (key + ".pcm")
        mic.tofile(path)
        record = {
            "scenario": key,
            "speaker": name,
            "rate": rate,
            "items": marks,
            "hash": sha256(path.read_bytes()).hexdigest(),
        }
        path.with_suffix(".json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(key, marks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("data/raw/piper"))
    p.add_argument("--dest", type=Path, default=Path("runs/race-audio"))
    p.add_argument("--online", action="store_true")
    p.add_argument(
        "--chat",
        action="store_true",
        help="Only prepare free chat and offline support questions",
    )
    p.add_argument("--speaker")
    p.add_argument("--rate", type=float, default=1.0)
    a = p.parse_args()
    voice = a.speaker or ("dmitri" if a.chat else "denis")
    run(a.dest, a.models, a.online, voice, a.rate, a.chat)
