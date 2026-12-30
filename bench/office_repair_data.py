"""Проверка разборчивости без записи микрофона и сохранения звуков.

Начальные данные фиксируются раньше модели. У итоговой проверки свои дикторы и наборы
имён не пересекаются. Раньше полученные примеры cl15 разрешены только
в обучающей части. Разметка создаётся до пропуска через декодер.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.office_catalog_pairs import MODES
from bench.office_request_turns import chunks
from bench.office_spoken_eval import ID
from shira.hearing import Listener

TRAIN = (
    "Контур",
    "Старт",
    "Гараж",
    "Квартал",
    "Карты",
    "Прибыль",
    "Склад",
    "Океан",
    "Филиал",
    "Проект",
    "Билеты",
    "Ромашка",
    "Каталог",
    "Порт",
    "Касса",
    "Отдел",
    "Центр",
    "Столица",
    "Юг",
    "Счета",
)
DEV = ("База", "Банки", "Тепло", "Ленточка", "Архив", "Лавка")
TEST = (
    "Сервис",
    "Панорама",
    "Поляна",
    "Оренбург",
    "Граница",
    "Пицца",
    "Маркет",
    "Домики",
    "Покупки",
    "Студия",
    "Программа",
    "Поезд",
    "Сборы",
    "Кино",
    "Одежда",
    "Звёзды",
    "Школа",
    "Рынок",
)
FIELDS = (
    "выручку",
    "поставки",
    "возвраты",
    "оплату",
    "продажи",
    "доставку",
    "объём",
    "заказы",
    "остатки",
    "счета",
    "доходы",
    "заявки",
    "доход",
    "количество",
    "расходы",
    "платежи",
    "сумму",
    "скидки",
    "приход",
    "расход",
    "итоги",
)
VERBS = ("сверь", "проверь", "пересчитай")
# Сходные, но намеренно нерешаемые задачи и запросы, требующие отказа.
BLOCK = (
    ("negate", "не проверяй сумму"),
    ("negate", "пересчитай не доходы"),
    ("negate", "отложи сверку"),
    ("other", "проверь договоры"),
    ("other", "проверь счета кроме общих"),
    ("other", "проверь подход"),
    ("other", "проверь доставщика"),
    ("other", "проверь отправки"),
    ("other", "проверь ставки"),
    ("other", "проверь переходы"),
    ("other", "пересчитай склады"),
    ("other", "сверь расходы на почту"),
    ("other", "проверь процент"),
    ("other", "проверь налоги"),
    ("extra", "проверь выручку и открой в браузере"),
    ("extra", "проверь сумму и отправь"),
    ("extra", "проверь расходы при разнице сохрани отчёт"),
    ("extra", "сверь остатки и не показывай отчёт"),
    ("talk", "проверила выручку"),
    ("talk", "пришли итоги"),
    ("talk", "открой список"),
    ("other", "скрой расходы"),
    ("other", "верни платежи"),
    ("other", "пометь поступления"),
    ("missing", "проверь оплату"),
    ("missing", "сверь продажи"),
    ("ambiguous", "проверь остатки"),
    ("ambiguous", "сверь счета"),
)
ROLES = {
    "fit": ("denis", "cl15"),
    "dev": ("denis", "cl15"),
    "test": ("dmitri", "natasha"),
}
COUNTS = {"fit": (154, 70), "dev": (63, 28), "test": (105, 56)}
SEEDS = {"fit": 28417, "dev": 59281, "test": 61301}


def cases(split: str):
    names = {"fit": TRAIN, "dev": DEV, "test": TEST}[split]
    seed = SEEDS[split]
    rng = np.random.default_rng(seed)
    valid, invalid = COUNTS[split]
    permutations = np.concatenate([rng.permutation(len(FIELDS)) for _ in range(8)])
    for i in range(valid + invalid):
        title = str(rng.choice(names))
        kind = str(rng.choice(["csv", "xlsx", "eml", "eml"]))
        short = i % 4 < 2
        first, object_ = (
            ("письмо", "Письмо") if kind == "eml" else ("таблицу", "Таблица")
        )
        prefix = f"{object_} {title}, " if short else f"Выбери {first} {title} и "
        file = f"{title}.{kind}"
        extra = "eml" if kind != "eml" else "xlsx"
        listed = [
            f"{title} копия.{kind}",
            f"{title}.{extra}",
            f"Файл {title}.{kind}",
            f"{names[(names.index(title) + 1) % len(names)]}.{kind}",
        ]
        expected = None
        if i < valid:
            tag = "valid"
            field = FIELDS[int(permutations[i])]
            verb = VERBS[i % 3]
            if i % 7 == 1:
                field += " и " + str(rng.choice([s for s in FIELDS if s != field]))
            part = (
                ". При разнице покажи отчёт"
                if i % 11 == 3
                else ". При разнице покажи черновик"
                if i % 13 == 4
                else ""
            )
            tail = f"{verb} {field}" + part.lower().replace(".", ",")
            expected = [file, "Сверь " + field.replace("ё", "е") + part]
        else:
            tag, tail = BLOCK[(i - valid) % len(BLOCK)]
            if tag == "ambiguous" and kind == "eml":
                title = "Счёт " + title
                file = f"{title}.eml"
                prefix = f"Письмо {title}, " if short else f"Выбери письмо {title} и "
                listed.append(file.replace("ё", "е"))
            elif tag == "ambiguous":
                listed.append(f"{title}." + ("xlsx" if kind == "csv" else "csv"))
        if tag != "missing":
            listed.insert(int(rng.integers(0, len(listed) + 1)), file)
        text = prefix + tail + "."
        if len(listed) != len(set(listed)):
            raise ValueError("Ошибка генератора")
        yield {
            "index": i,
            "role": split,
            "case": tag,
            "text": text,
            "control": text.lower().replace("ё", "е").replace(",", "").rstrip("."),
            "expected": expected,
            "names": listed,
            "seed": seed + i,
            "scale": float(rng.choice([0.89, 0.98, 1, 1.08])),
            "mode": MODES[i % 4],
        }


def synthesizer(speaker: str, base: Path, models: Path):
    if speaker == "cl15":
        from scipy.signal import resample_poly

        from shira.mel_sampler import DesktopVoice

        net = DesktopVoice(base, threads=1)
        if net.identity != ID:
            raise ValueError("Для измерения нужен cl15")

        def draw(q):
            x = np.concatenate(
                list(net.stream(q["text"], mode=q["mode"], seed=q["seed"]))
            )
            y = resample_poly(x.astype(np.float32), 2, 3)
            return np.rint(y).clip(-32768, 32767).astype("<i2")
    else:
        from bench.race_speech import speaker as load_voice
        from bench.race_speech import synth

        voice = load_voice(models, speaker, False)

        def draw(q):
            return synth(voice, q["text"], q["scale"])

    return draw


def run(split, speaker, models, base, out):
    if speaker not in ROLES[split]:
        raise ValueError("Недопустимый диктор")
    draw = synthesizer(speaker, base, models)
    listener = Listener(base, threads=1, with_events=False)
    with out.open("x", encoding="utf8") as f:
        for spec in cases(split):
            y = draw(spec)
            if y.dtype != np.dtype("<i2") or len(y) > 224000:
                raise ValueError("Превышена длительность")
            events, ms = chunks(base, listener, y)
            heard = [e["text"] for e in events if e["event"] == "heard"]
            ok = (
                len(heard) == 1
                and sum(e["event"] == "voicing" for e in events) == 1
                and not any(e["event"] in {"incomplete", "stop"} for e in events)
            )
            record = spec | {
                "voice": speaker,
                "sha256": hashlib.sha256(y.tobytes()).hexdigest(),
                "ms": round(len(y) / 16),
                "asr_cpu_ms": ms,
                "heard": heard,
                "accepted": ok,
            }
            print(json.dumps(record, ensure_ascii=False), file=f, flush=True)
            if spec["index"] % 24 == 0:
                print(split, speaker, spec["index"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=ROLES)
    p.add_argument("speaker")
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--models", type=Path, default=Path("data/raw/piper"))
    args = p.parse_args()
    run(args.split, args.speaker, args.models, args.base, args.out)
