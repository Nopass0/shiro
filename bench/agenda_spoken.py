"""Speech upstream of grounded planning. Reuse the same PCM in every ablation."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from bench.phrase_assets import verify
from bench.phrase_listen import save
from shira.duplex import BLOCK, Decoder, Front
from shira.hearing import Listener
from shira.mel_sampler import DesktopVoice
from shira.phrasing import EVENTS, NOUNS

# The first group is for integration, the second for first-pass transfer.
DEV = [
    "Родник",
    "Лента",
    "Капля",
    "Старый порт",
    "Сова",
    "Берег",
    "Волна",
    "Клубника",
    "Тишина",
    "Аллея",
    "Тихий город",
    "Красный мост",
]
HOLD = [
    "Карамель",
    "Рябина",
    "Голос",
    "Зелёная аптека",
    "Тропинка",
    "Песок",
    "Кристалл",
    "Часы",
    "Радость",
    "Ветер",
    "Тёплый берег",
    "Белая лодка",
]
DIFFERENT = [
    "Родники",
    "Ленты",
    "Капли",
    "Новый порт",
    "Совет",
    "Оберег",
    "Луна",
    "Черника",
    "Вершина",
    "Лилия",
    "Тихий двор",
    "Красный свет",
    "Карусель",
    "Малина",
    "Голоса",
    "Зелёный чай",
    "Тропинки",
    "Пески",
    "Кристаллы",
    "Весы",
    "Молодость",
    "Вечер",
    "Тёплый ветер",
    "Белая ложка",
]


def sentences(held=False):
    projects = HOLD if held else DEV
    for i, key in enumerate(projects):
        for j in range(3):
            k = (i + 2 * j) % 6
            a, b, _, _, p, _ = NOUNS[EVENTS[k]].split()
            q = [
                f"Напиши подтверждение {b} по проекту {key}.",
                f"Составь напоминание о {p} по проекту {key}.",
                f"Напиши отказ от {b} по проекту {key}.",
            ][j]
            if held:
                q = [
                    f"Подготовь текст подтверждения {b} для проекта {key}.",
                    f"Напиши короткое напоминание о {p} для проекта {key}.",
                    f"Составь вежливый отказ от {b} по проекту {key}.",
                ][j]
            hour = (8 + 3 * j + i) % 24
            minute = (7 * i + 15 * j) % 60
            other = DIFFERENT[(12 if held else 0) + i]
            yield {
                "topic": EVENTS[k],
                "act": ["confirm", "remind", "decline"][j],
                "key": key,
                "q": q,
                "expected": hour * 60 + minute,
                "lines": [
                    f"Проект «{other}». {a.capitalize()} в 07:30.",
                    f"Проект «{key}». {NOUNS[EVENTS[(k + 1) % 6]].split()[0].capitalize()} в 07:50.",
                    f"Проект «{key}». {a.capitalize()} в {hour:02}:{minute:02}.",
                ],
            }
    for i, key in enumerate(projects):
        other = DIFFERENT[(12 if held else 0) + i]
        q = [
            f"Отправь подтверждение встречи по проекту {key}.",
            f"Когда встреча по проекту {key}?",
            f"Напиши подтверждение встречи по проекту {other}.",
            f"Не пиши подтверждение встречи по проекту {key}.",
        ][i % 4]
        yield {
            "topic": "meeting",
            "act": "confirm",
            "key": key,
            "q": q,
            "expected": None,
            "lines": [f"Проект «{key}». Встреча в 18:15."],
        }


class Stream:
    def __init__(self, base):
        self.events = []
        self.queue = []
        self.front = Front(
            base, Path("models"), self.events.append, self.queue.append, lambda *_: None
        )
        self.decoder = Decoder(
            Listener(base, threads=1, with_events=False), self.events.append
        )

    def hear(self, pcm, lead=30, rate=24000):
        x = (
            pcm
            if rate == 16000
            else np.rint(resample_poly(pcm.astype("f"), 2, 3))
            .clip(-32768, 32767)
            .astype("<i2")
        )
        x = np.pad(x, (BLOCK * lead, (-len(x)) % BLOCK + BLOCK * 32))
        self.events.clear()
        self.queue.clear()
        self.front.reset()
        for v in x.reshape(-1, BLOCK):
            self.front.packet(v)
        self.front.end()
        for mode, idx, val in self.queue:
            self.decoder.consume((mode, idx, "document" if mode == "start" else val))
        return [z["text"] for z in self.events if z["event"] == "heard"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--held", action="store_true")
    p.add_argument(
        "--speaker", choices=["denis", "natasha", "dmitri", "cl15"], default="cl15"
    )
    p.add_argument("--piper", type=Path)
    a = p.parse_args()
    a.dir.mkdir(exist_ok=True, parents=True)
    assets = verify(a.base, a.dir, create=not a.reuse)
    if a.speaker == "cl15":
        net = None if a.reuse else DesktopVoice(a.base, threads=1, turn_pauses=True)
        rate = 24000
    else:
        from bench.race_speech import SPEAKERS, speaker, synth

        net = None if a.reuse else speaker(a.piper, a.speaker, False)
        assets["test_voice"] = SPEAKERS[a.speaker]
        rate = 16000
    replay = Stream(a.base)
    records = []
    for i, case in enumerate(sentences(a.held)):
        path = a.dir / f"{i:03}.wav"
        if net is not None:
            signal = (
                synth(net, case["q"])
                if rate == 16000
                else np.concatenate(
                    list(
                        net.stream(
                            case["q"],
                            style="neutral",
                            rate=1.0,
                            expression={},
                            seed=None,
                        )
                    )
                )
            )
            save(path, signal, rate=rate)
        with wave.open(str(path), "rb") as f:
            assert (f.getsampwidth(), f.getframerate(), f.getnchannels()) == (
                2,
                rate,
                1,
            )
            pcm = np.frombuffer(f.readframes(f.getnframes()), "<i2")
        transcripts = [replay.hear(pcm, lead, rate) for lead in (30, 38)]
        records.append(
            dict(i=i, **case, heard=transcripts, seconds=round(len(pcm) / rate, 4))
        )
        print(i, *transcripts, flush=True)
        (a.dir / "raw.json").write_text(
            json.dumps(
                {
                    "assets": assets,
                    "held": a.held,
                    "speaker": a.speaker,
                    "rows": records,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf8",
        )


if __name__ == "__main__":
    main()
