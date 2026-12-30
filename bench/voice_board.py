"""Check a held set of Russian chess and interface words in streamed cl15 speech.

Both arms share the text-derived seed, speed and speaker profile. Disable only
the rare-word preparation in the control. The first panel records development
material. Report transfer on the second panel separately.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench.voice_challenge import score, verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_coda import STYLES, summarize
from bench.voice_links import save
from bench.voice_noise import Judge
from shira import mel_coda
from shira.language import clean
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice

DEVELOPMENT = (
    ("На краю доски остался белый конь.", "конь"),
    ("В конце партии я пожертвовала пешку.", "пешку"),
    ("Сейчас я не вижу чёрного ферзя.", "ферзя"),
    ("Этот конь может перепрыгнуть через другие фигуры.", "конь"),
    ("Чтобы выиграть ещё одну пешку,", "пешку"),
    ("Красиво ты поймал моего ферзя!", "ферзя"),
    ("Белый конь стоит на чёрном поле.", "конь"),
    ("Поставь на свободное поле пешку.", "пешку"),
    ("Если отпустить сейчас ферзя,", "ферзя"),
    ("Как ходит конь?", "конь"),
    ("Нельзя оставлять без защиты последнюю пешку.", "пешку"),
    ("Слон забрал чёрного ферзя.", "ферзя"),
    ("Чёрный конь угрожает сразу двум фигурам!", "конь"),
    ("Получилось провести пешку!", "пешку"),
    ("Нельзя терять своего ферзя.", "ферзя"),
    ("Ты заметил, куда исчез мой конь?", "конь"),
    ("Я выбрала не ту пешку.", "пешку"),
    ("Противник рано вывел ферзя.", "ферзя"),
    ("Может быть, конь защитит короля?", "конь"),
    ("За один ход до конца я забрала пешку.", "пешку"),
    ("Превращаю последнюю фигуру в ферзя!", "ферзя"),
    ("На рисунке большой деревянный конь.", "конь"),
    ("Я обменяла слона на пешку.", "пешку"),
    ("Даже самый сильный игрок иногда теряет ферзя.", "ферзя"),
    ("На афише нарисован красный конь.", "конь"),
    ("Ты забрал мою самую важную пешку!", "пешку"),
    ("Попробуй прижать к краю доски ферзя.", "ферзя"),
    ("Здесь конь на следующем ходу встанет в центр.", "конь"),
    ("Если отдать противнику эту пешку,", "пешку"),
    ("Не торопись возвращать ферзя,", "ферзя"),
)

TRANSFER = (
    ("Между двумя ладьями оказался конь.", "конь"),
    ("Хочу оставить себе только одну пешку.", "пешку"),
    ("Даже без ладьи можно поймать ферзя.", "ферзя"),
    ("Кто забрал у меня единственный ключ?", "ключ"),
    ("Белый конь перепрыгнул через весь ряд.", "конь"),
    ("Сначала убери из центра белую пешку,", "пешку"),
    ("Чёрные снова предлагают разменять ферзя.", "ферзя"),
    ("Я нашла запасной ключ!", "ключ"),
    ("Левый конь пока не двигался с места.", "конь"),
    ("У нас получилось провести вторую пешку!", "пешку"),
    ("До сих пор не могу найти своего ферзя.", "ферзя"),
    ("Открой список и скопируй нужный ключ.", "ключ"),
    ("Видишь, как далеко теперь стоит конь?", "конь"),
    ("Давай сначала попробуем защитить пешку.", "пешку"),
    ("Чтобы прижать белого ферзя,", "ферзя"),
    ("Попробуй открыть синий сундук и забери ключ.", "ключ"),
    ("А если конь уйдёт на край доски?", "конь"),
    ("Слон может съесть ещё одну пешку.", "пешку"),
    ("Впервые удалось выиграть у тебя ферзя!", "ферзя"),
    ("В верхней строчке появился новый ключ.", "ключ"),
    ("Именно конь решит исход этой партии.", "конь"),
    ("Подсвети на доске отставшую пешку.", "пешку"),
    ("Я пропустила нападение на ферзя.", "ферзя"),
    ("Если сейчас потерять серебряный ключ,", "ключ"),
    ("На полке стоял игрушечный конь.", "конь"),
    ("Попробуй довести до края крайнюю пешку.", "пешку"),
    ("Король оказался под защитой ферзя.", "ферзя"),
    ("Покажи, где лежит гаечный ключ.", "ключ"),
    ("Конь может закрыть опасное поле.", "конь"),
    ("Я бы сейчас взяла твою пешку.", "пешку"),
    ("За три хода до конца он отдал ферзя.", "ферзя"),
    ("У тебя остался второй ключ?", "ключ"),
    ("Ваш конь только что сделал первый ход.", "конь"),
    ("Ты забрала мою проходную пешку!", "пешку"),
    ("Если не отвести сейчас ферзя,", "ферзя"),
    ("Для этой двери подходит другой ключ.", "ключ"),
    ("На картинке изображён скачущий конь.", "конь"),
    ("Чтобы спасти чёрную пешку,", "пешку"),
    ("Соперник не заметил угрозы и потерял ферзя.", "ферзя"),
    ("В левом углу я вижу маленький ключ.", "ключ"),
)
TAGS = ("plain", "guard")


def samples(transfer):
    if transfer:
        return [
            (
                STYLES[(5 * i + i // 4 + 3) % len(STYLES)],
                s,
                w,
                (0.87, 1.0, 1.0, 1.08, 1.16)[(i * 3 + 1) % 5],
            )
            for i, (s, w) in enumerate(TRANSFER)
        ]
    return [
        (
            STYLES[(i + 3 * i // 8) % len(STYLES)],
            s,
            w,
            (0.90, 1.0, 1.0, 1.07, 1.15)[(i * 3) % 5],
        )
        for i, (s, w) in enumerate(DEVELOPMENT)
    ]


def render(v, text, style, rate, active):
    prepare = mel_coda.prepare
    with patch.object(
        mel_coda,
        "prepare",
        wraps=prepare if active else lambda text, **kwargs: (text, None),
    ):
        st = time.process_time()
        stream = v.stream(text, style=style, rate=rate, continues=text.endswith(","))
        first = next(stream)
        start = time.process_time()
        y = np.concatenate([first, *stream])
        total = time.process_time() - st
    return y, {
        "cpu_first": 1000 * (start - st),
        "duration": len(y) / 24,
        "cpu_rtf": total * 24000 / len(y),
    }


def report(meta, results):
    return summarize(meta, results, tags=TAGS, target="target_word_points")


def absent(hypothesis, word):
    words = hypothesis.split()
    return word not in words if word == "конь" else words[-1:] != [word]


def main():
    import soundfile as sf

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/voice_board.json"))
    p.add_argument("--transfer", action="store_true")
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    v = DesktopVoice(args.base, threads=1)
    if v.identity != SOURCE or not v.clusters or not v.boundaries:
        raise ValueError("install matching cl15 speech profiles")
    v.fast_cpu = False
    prompts = samples(args.transfer)
    meta = {
        "panel": "transfer" if args.transfer else "development",
        "source": v.identity,
        "threads": 1,
        "block": 64,
        "asr": digest(args.asr / "tone.onnx"),
        "training_examples_checked": verified_count(
            [(style, text) for style, text, _, _ in prompts],
            args.source,
            args.source / "cl15/report.json",
        ),
    }
    judge = Judge(args.asr)
    list(v.stream("Проверка звука."))
    results = {t: {} for t in TAGS}
    for i, (style, text, word, rate) in enumerate(prompts):
        hashes = set()
        for tag in TAGS if i % 2 else TAGS[::-1]:
            y, row = render(v, text, style, rate, tag == "guard")
            path = args.work / f"{i:02d}-{tag}.wav"
            sf.write(path, y, 24000, subtype="PCM_16")
            row.update(score(judge, text, y.astype("f") / 32768))
            if word not in clean(text).split():
                raise ValueError("missing target")

            row.update(
                text=text,
                style=style,
                rate=rate,
                word=word,
                lost=sum(absent(row[k], word) for k in ("hyp", "hyp_220")),
                sha256=digest(path),
            )
            hashes.add(row["sha256"])
            results[tag][str(i)] = row
            print(
                i, tag, word, row["lost"], row["errors"], row["errors_220"], flush=True
            )
        save(args.work / "raw.json", {"meta": meta, "results": results})
        if len(hashes) != 2:
            raise ValueError("expected a different rendering")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    save(args.out, report(meta, results))


if __name__ == "__main__":
    main()
