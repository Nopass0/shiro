"""Isolate a single private value, with no context and with a fixed spoken prompt.

The practice profile knows which field is open. Do not use raw dictation to
launch actions. Test labels stay out of any word-list building process.
"""

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import numpy as np

from bench.help_voice_data import Stream
from bench.race_speech import speaker, synth
from bench.slot_examples import KEYS, clean, groups

MORE = (
    ["Платон", "Тамара", "Арсений", "Лидия", "Ефим", "Зинаида", "Ольга", "Антон", "Альберт", "Люба", "Всеволод", "Яков", "Леся", "Станислав", "Гриша", "Герман", "Есения", "Вероника", "Карина", "Виктория", "Александра", "Артур", "Леся", "Святослав", "Юрий", "Виталий", "Даниил", "Эдуард", "Рита", "Никита", "Марианна", "Евдокия", "Гавриил", "Василиса", "Лилия", "Матвей", "Валерий", "Шамиль", "Руслан", "Олеся", "Альбина", "Костя", "Надежда", "Тихон", "Вадим", "Маргарита", "Устин", "Аркадий", "Эльвира", "Анатолий", "Саша", "Ярослава", "Кристина", "Дина", "Галина"],
    ["Кемерово", "Кострома", "Елец", "Зеленоград", "Новороссийск", "Братск", "Кызыл", "Чита", "Владикавказ", "Сыктывкар", "Астрахань", "Севастополь", "Ейск", "Волжский", "Краснодар", "Павловск", "Анапа", "Дербент", "Суздаль", "Ачинск", "Владикавказ", "Реутов", "Балашиха", "Азов", "Шахты", "Новочеркасск", "Тула", "Киров", "Кострома", "Энгельс", "Воркута", "Раменское", "Химки", "Омск", "Петербург", "Ялта", "Боровск", "Дзержинск", "Калининград", "Смоленск", "Витебск", "Полоцк", "Углич", "Хабаровск", "Салават", "Мытищи", "Кировск", "Гатчина", "Петрозаводск", "Ессентуки", "Жуковский", "Долгопрудный", "Лобня", "Торжок", "Серпухов", "Королёв", "Кронштадт"],
)
NEG = (
    "Не надо",
    "Отмена",
    "Повтори",
    "Остановись",
    "Эту строку пропусти",
    "Открой браузер",
    "Не трогай",
    "Какой город",
    "Нажми на кнопку",
    "Я передумал",
    "Выбери сама",
    "Ничего",
    "Без имени",
    "Оставь как есть",
    "Пока пусто",
    "Мне нужна помощь",
    "Не помню",
    "Стоп",
    "Не уверена",
    "Погоди",
    "Отправь письмо",
    "Подтверждаю",
    "Пропусти",
    "Назад",
    "Другой вариант",
    "Введи пароль",
    "Сбрось поле",
    "Отложи",
    "Выйди из режима",
    "Пауза",
    "Давай потом",
    "Запусти калькулятор",
    "Можешь выбрать",
    "Нет не так",
    "Только пример",
    "Нельзя",
    "Перестань",
    "Запомни меня",
    "Какая погода",
    "Привет",
    "Отмени задание",
    "А дальше",
    "Ничего не выбирай",
    "Ой ошиблась",
    "Давай заново",
)
PARTS = ("train", "dev", "test", "fresh")
SPEAKERS = {
    "train": ("denis", "natasha"),
    "dev": ("denis", "natasha"),
    "test": ("dmitri",),
    "fresh": ("dmitri",),
}


def field_words(part):
    if part != "fresh":
        return [g.copy() for g in groups(part)[:2]]
    used = {clean(x) for part in PARTS[:3] for gram in groups(part) for x in gram}
    return [
        list(dict.fromkeys(v for v in more if clean(v) not in used)) for more in MORE
    ]


def items(part):
    result = []
    rnd = random.Random(583 + PARTS.index(part) * 294)
    for voice in SPEAKERS[part]:
        groups = field_words(part)
        for j, values in enumerate(groups):
            field = KEYS[j]
            for i, value in enumerate(values):
                for mode in ("bare", "prefix", "frame"):
                    text = {
                        "bare": value,
                        "prefix": field + " " + value,
                        "frame": "здесь " + value + " точка",
                    }[mode]
                    result.append(
                        (
                            voice,
                            mode,
                            field,
                            text.capitalize() + ".",
                            clean(value),
                            round(rnd.uniform(0.965, 1.071), 3),
                        )
                    )
        for k, neg in enumerate(NEG):
            if k % 4 == PARTS.index(part):
                for j, field in enumerate(KEYS[:2]):
                    result.append(
                        (
                            voice,
                            "control",
                            field,
                            neg + ".",
                            "",
                            round(rnd.uniform(0.965, 1.071), 3),
                        )
                    )
    rnd.shuffle(result)
    return result


def main(args):
    cache = args.out / args.part
    cache.mkdir(exist_ok=True, parents=True)
    graph = hashlib.sha256(args.graph.read_bytes()).hexdigest()
    part = args.part
    sequence = items(part)
    if args.audit:
        for key in PARTS:
            cases = items(key)
            print(
                key,
                len(cases),
                list(map(len, field_words(key))),
                hashlib.sha256(repr(cases).encode()).hexdigest(),
            )
        return
    t = time.perf_counter()
    asr = Stream(args.graph)
    nets = {}
    count = 0
    for idx, row in enumerate(sequence):
        if idx % args.total != args.fold:
            continue
        name, _, _, q, _, rate = row
        stamped = json.dumps(row)
        dst = cache / f"{idx:05d}.npz"
        if dst.exists():
            with np.load(dst, allow_pickle=False) as file:
                assert str(file["stamp"]) == stamped and graph == str(file["graph"])
            continue
        if name not in nets:
            nets[name] = speaker(args.voices, name, args.online)
        x = synth(nets[name], q, rate)
        raw, scores = asr.process(x)
        count += 1
        assert not raw or re.fullmatch("[а-яё ]+", raw)
        tmp = dst.with_suffix(".writing")
        with tmp.open("wb") as handle:
            np.savez(
                handle,
                stamp=stamped,
                raw=raw,
                scores=scores.astype("<f2"),
                graph=graph,
                duration=len(x),
            )
        tmp.replace(dst)
        if count % 50 == 1:
            print(part, idx, count, round(time.perf_counter() - t, 1), flush=True)
    print(part, count, round(time.perf_counter() - t, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=PARTS)
    p.add_argument("--out", type=Path, default=Path("runs/relay/one"))
    p.add_argument("--graph", type=Path, default=Path(".local/models/tone.onnx"))
    p.add_argument("--voices", type=Path, default=Path("data/raw/piper"))
    p.add_argument("--total", type=int, default=1)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--online", action="store_true")
    p.add_argument("--audit", action="store_true")
    main(p.parse_args())
