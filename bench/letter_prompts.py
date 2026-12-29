"""Speech-through-frontend checks. External voices are for test input only."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bench.letter_trace import Capture
from bench.race_speech import speaker, synth
from bench.spoken_prefix import QUERIES
from shira.duplex import BLOCK, Decoder, Front
from shira.hearing import Listener
from shira.language import clean

# Different wording and entities from the simple prefix timing exercise.
OPEN = (
    "Почему мокрые волосы дольше сохнут в ванной?",
    "Откуда взялось выражение тише воды ниже травы?",
    "Составь небольшое приглашение на прогулку по набережной.",
    "Как в двух словах похвалить друга за отличный доклад?",
    "Подбери лёгкий рецепт рисовой каши с яблоком.",
    "Как запомнить названия всех месяцев по порядку?",
    "Расскажи о различии между озером и прудом.",
    "Как понять что пора пересадить домашнее растение?",
    "Объясни зачем в велосипедном колесе столько спиц.",
    "Почему при морозе скрипит снег под ногами?",
    "Каким образом измерить длину окружности без линейки?",
    "Сколько минут занимает свет от солнца до земли?",
    "Как сказать по другому что я немного опоздаю?",
    "Почему теннисный мяч отскакивает от пола?",
    "Придумай шутку про рассеянного профессора и зонтик.",
    "Как объяснить бабушке что такое электронная подпись?",
    "Скажи как аккуратно сложить бумажный самолётик.",
    "Что хорошего почитать в дороге про животных?",
    "Как правильно сушить листья мяты для зимнего чая?",
    "Почему у соседей сверху иногда слышны шаги?",
    "Какие отличия у солнечного и лунного затмения?",
    "Зачем лесные птицы улетают на юг осенью?",
    "Почему камень быстро тонет а корабль плавает?",
    "Помоги сформулировать извинение за пропущенную встречу.",
)
PROTECTED = (
    "Остановись.",
    "Хватит.",
    "Стоп.",
    "Не надо.",
    "Отмени.",
    "Не нажимай на эту кнопку.",
    "Ничего не отправляй.",
    "Нет не открывай файл.",
    "Не надо подтверждать.",
    "Не переноси готовый отчёт в другую папку.",
    "Сначала прочитай но письмо пока не отправляй.",
    "Давай отменим последнее действие.",
    "Сколько будет девятнадцать умножить на семь?",
    "Который сейчас час?",
    "Запомни меня зовут Евгений.",
    "Меня зовут Александра а её зовут Катя.",
    "Покажи стрелкой.",
    "Покажи крупнее.",
    "Вперёд.",
    "Поверни налево.",
    "Сначала поверни направо а потом прыгай.",
    "Открой проводник.",
    "Напечатай пару слов.",
    "Уменьши громкость на двадцать процентов.",
)


def run(args):
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    net = Listener(args.base, 1, with_events=False)
    net.asr = Capture(net.asr)
    events = []

    def ingest(ev):
        if ev["event"] in ("heard", "stop", "incomplete"):
            events.append(ev.copy())

    dec = Decoder(net, ingest)
    front = Front(args.base, args.models, ingest, dec.consume, lambda *_: None)
    start = time.perf_counter()
    group = (
        QUERIES
        if args.panel == "prefix"
        else OPEN
        if args.panel == "questions"
        else PROTECTED
    )
    summary = []
    for i, voice in enumerate(("denis", "natasha", "dmitri")):
        gen = speaker(args.voices, voice, False)
        for j, body in enumerate(group[i::3] if args.panel == "prefix" else group):
            target = root / f"{voice}-{j:02d}.npz"
            events.clear()
            front.reset()
            net.asr.rows.clear()
            rate = (1.0, 0.92, 1.06, 1.0)[(j + i) % 4]
            pcm = synth(gen, body, rate)
            samples = np.pad(pcm, (8192, 16000))
            for k in range(0, len(samples) - BLOCK + 1, BLOCK):
                front.packet(samples[k : k + BLOCK])
            front.end()
            final = [x for x in events if x["event"] == "heard"]
            info = {"speaker": voice, "n": j, "input": body, "events": events}
            summary.append(info)
            if net.asr.rows and len(final) == 1:
                rows = np.concatenate(net.asr.rows, axis=0)
                np.savez(
                    target,
                    rows=rows,
                    ref=clean(body),
                    fold=1,
                    baseline=clean(final[0]["text"]),
                    name=target.stem,
                )
            if j % 4 == 0:
                print(voice, j, round(time.perf_counter() - start, 2), flush=True)
    (root / "events.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--panel", choices=["prefix", "questions", "controls"], default="prefix"
    )
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--voices", type=Path, default=Path("data/raw/piper"))
    run(p.parse_args())
