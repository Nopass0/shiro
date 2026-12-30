"""Small spoken question bank with disjoint project names and held-out voice.

Only synthetic test speech is used here. An acoustic example is a sequence
of scores from the deployed, streaming T-One recognizer. PCM is ephemeral.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from bench.race_speech import speaker, synth
from shira.hearing import Listener

# Each set contains a lexical near-miss, not a distractor with a random embedding.
PAIR = {
    "train": "Север Северок|Роза Росы|Полет Поле|Радуга Ладога|Маяк Моряк|Орёл Орех|Поток Восток|Лист Лифт|Река Рука|Радар Закат|Магнит Гранит|Весна Волна|Ручей Музей|Озеро Облако|Атлас Атом|Рысь Рис|Сосна Сова|Бриз Риф|Гроза Гора|Прибой Приём|Сад Сады|Альфа Альт|Луч Ключ|Буран Курант|Зенит Звезда|Уют Салют|Волга Влага|Мастер Мост|Город Голод|Барс Марс|Флот Плот|Тропа Труба|Янтарь Январь|Крыло Крылья|Сила Смена|Аврора Арена|Ветер Вечер|Свет Совет|Лазурь Лазер|Луна Лена|Заря Заряд|Чайка Майка|Букет Бюджет|Компас Космос|Камень Пламя|Фокус Форум|Ритм Рим|Нефрит Нефть|Искра Икра|Тайга Тайна|Перрон Пирог|Старт Сталь|Невод Вывод|Спорт Порт|Ручка Речка|Бор Борис|Куб Клуб|Дым Дом|Апрель Ампер|Дуб Дух",
    "dev": "Мечта Почта|Сокол Сок|Море Горе|Сфера Вера|Титан Туман|Степь Цепь|Лес Лев|Кедр Кадр|Берег Берет|Салат Салон|Цвет Светоч|Вершина Машина|Парк Пара|Шар Шаг|Вязь Связь|Гамма Дама",
    "held": "Финиш Финик|Липа Лира|Клён Лён|Снег След|Звон Звук|Тюльпан Ураган|Стела Стрела|Мостик Костик|Синий Иней|Полюс Парус|Угол Уголь|Чудо Блюдо|Медведь Медаль|Вход Восход|Ель Цель|Фонарь Якорь|Дождь Вождь|Скала Шкала|Феникс Финист|Станция Санкция|Гнездо Весло|Кора Коза|Ракета Газета|Рубин Камни|Пульт Пульс|Эхо Ухо|Класс Глаз|Рак Мак|Судно Утро|Касса Масса|Канал Канат|Палуба Пагода",
}
ASK = {
    "train": (
        "Сколько потратили на проект",
        "Какой бюджет проекта",
        "Кто отвечает за проект",
        "Сколько денег выделили на проект",
        "Когда сдача проекта",
        "Назови расходы по проекту",
        "Где встреча по проекту",
        "Какая сумма для проекта",
        "Сколько осталось у проекта",
        "А расходы на проект",
    ),
    "dev": (
        "Какой был бюджет у проекта",
        "Когда закрыли проект",
        "Какой бюджет проекта",
        "Сколько потратили на проект",
        "Кто сейчас ведёт проект",
    ),
    "held": (
        "Кто главный в проекте",
        "А какая смета у проекта",
        "Назови мне срок по проекту",
        "Сколько уже ушло на проект",
        "Какой отдел ведёт проект",
        "Сколько выделено на проект",
    ),
}
VOICES = {
    "train": ["denis", "natasha"],
    "dev": ["denis", "natasha", "dmitri"],
    "held": ["dmitri"],
}


def plan(split, name):
    rng = random.Random(7351 + sum(map(ord, name + split)))
    for pair in PAIR[split].split("|"):
        a, b = pair.split()
        for first, other in [(a, b), (b, a)]:
            for i in range(3 if split != "held" else 4):
                q = rng.choice(ASK[split])
                suffix = rng.choice(["два", "три", "один", "четыре"]) if i == 1 else ""
                expected = (first + " " + suffix).strip()
                text = q + " " + expected + "?"
                yield {
                    "exemplar": first,
                    "rival": other,
                    "target": expected,
                    "prompt": q,
                    "text": text,
                    "rate": rng.choice([0.96, 1.0, 1.055, 1.1]),
                    "shift": rng.randrange(16, 296),
                }


def process(m, signal, shift):
    m.reset()
    m.turn_scores = []
    m.score_limit = 18
    x = np.pad(signal, (shift * 16, 4 * 4800))
    count = len(x) // 4800
    for part in x[: count * 4800].reshape(count, 4800):
        m.recognize(part)
    if not m.turn_scores:
        return None
    return m.buffer.strip(), np.concatenate(m.turn_scores)


def build(args):
    key = args.speaker
    m = Listener(args.base, 1, False)
    tts = speaker(args.piper, key, args.online)
    for split in args.parts:
        if key not in VOICES[split]:
            continue
        out = args.dest / split
        out.mkdir(exist_ok=True, parents=True)
        n = 0
        labels = []
        for i, spec in enumerate(plan(split, key)):
            path = out / f"{key}-{i:04d}.npz"
            if not path.exists():
                raw = synth(tts, spec["text"], spec["rate"])
                wave = (
                    (
                        raw.astype(np.float32)
                        * (15100 / max(1.0, abs(raw.astype(float)).max()))
                    )
                    .round()
                    .astype("<i2")
                )
                y = process(m, wave, spec["shift"])
                if y is None:
                    continue
                text, logp = y
                with path.with_suffix(".part").open("wb") as stream:
                    np.savez_compressed(
                        stream,
                        metadata=json.dumps(spec, ensure_ascii=False),
                        transcript=text,
                        scores=logp.astype("<f2"),
                    )
                path.with_suffix(".part").replace(path)
            with np.load(path, allow_pickle=False) as f:
                assert json.loads(str(f["metadata"])) == spec
            labels.append(hashlib.sha256(path.read_bytes()).hexdigest())
            n += 1
            if n % 50 == 0:
                print(split, key, n, flush=True)
        card = {
            "examples": n,
            "speaker": key,
            "order": hashlib.sha256("".join(labels).encode()).hexdigest(),
        }
        (out / f"{key}.json").write_text(json.dumps(card, indent=2) + "\n")
        print(split, card, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("speaker", choices=("denis", "natasha", "dmitri"))
    p.add_argument("--piper", default=Path("data/raw/piper"), type=Path)
    p.add_argument("--base", default=Path(".local/models"), type=Path)
    p.add_argument(
        "--parts", choices=tuple(PAIR), nargs="+", default=("train", "dev", "held")
    )
    p.add_argument("--online", action="store_true")
    build(p.parse_args())
