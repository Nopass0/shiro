"""Compare two ways to produce «ой» from the same local, single-voice model.

The spoken variant retains a short predicted intake of breath. The vowel and
glide now come from cl15. Check that positive reactions and shouted words not
covered by this adapter remain unchanged. No microphone or network access.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.voice_articulation import synthesize
from bench.voice_challenge import Judge, paired, score, summarize, verified_count
from bench.voice_clock import BASE, ROOT, digest
from bench.voice_expression_eval import Turn
from bench.voice_link import Clock
from bench.voice_reactions_eval import Trace, junction, paired_marks
from shira.mel_dialogue import Dialogue
from shira.mel_expression import Expression
from shira.mel_profile import VoiceProfile
from shira.mel_reactions import Reactions
from shira.mel_sampler import DesktopVoice

# Compared several onset durations on these cases after the first pass.
REVIEW = (
    ("file", "Ой, в этой папке лежит совсем другая таблица."),
    ("name", "Ой, прости, я неправильно расслышала твоё имя."),
    ("voice", "Ой, а я тебя перебила? Продолжай, я слушаю."),
    ("clock", "Ой, погоди, у нас же встреча через пять минут."),
    ("pen", "Ой, я оставила карандаш на столе у окна."),
    ("laugh", "Ой, ты тоже слышал, как кто-то засмеялся?"),
    ("map", "Ой, вот куда пропала карта нашего острова!"),
    ("address", "Ой, подожди, сначала надо проверить адрес."),
    ("camera", "Ой, теперь на экране виден только угол комнаты."),
    ("desk", "Ой, на рабочем столе ещё одно окно."),
    ("line", "Ой, эту строку мы уже проверяли два раза."),
    ("window", "Ой, смотри, за окном на ветку села птичка!"),
    ("detail", "Ой, кажется, эта деталь лежит вверх ногами."),
    ("noise", "Ой, а откуда такой странный шум?"),
    ("game", "Ой, ты нашёл проход прямо за водопадом!"),
    ("help", "Ой! А ты хотел попробовать решить сам?"),
    ("keys", "Ой! Так это были твои ключи?"),
    ("turn", "Ой! Мы чуть не пропустили нужный поворот."),
    ("piece", "Ой! Маленький кусочек закатился под доску."),
    ("sky", "Ой! Как красиво отражается небо в воде!"),
    ("bishop", "Ой! А я совсем забыла про твоего слона."),
    ("cup", "Ой! Чуть не задела твою чашку."),
    ("search", "Ой, я пропустила последнюю строчку. Сейчас найду."),
    ("concert", "Ой, а вы уже успели купить билеты на концерт?"),
)

SECOND_REVIEW = (
    ("busy", "Ой, я не заметила, что ты уже начал ответ."),
    ("train", "Ой, минуту, наш поезд отходит с другой платформы!"),
    ("wheel", "Ой, колесо мышки сработало два раза."),
    ("new", "Ой, а можно я покажу тебе другой вариант?"),
    ("path", "Ой, позади домика есть маленькая тропинка."),
    ("ink", "Ой, здесь синяя полоска перешла на другую страницу."),
    ("choice", "Ой, мне кажется, тебе нужен второй вариант."),
    ("note", "Ой, последнее сообщение пришло только что."),
    ("fog", "Ой, я сразу и не разглядела тебя в тумане."),
    ("trace", "Ой, чуть не забыла обвести нужный ответ."),
    ("reverse", "Ой, а ты пробовал повернуть в другую сторону?"),
    ("mail", "Ой, у нас два письма с одинаковой темой."),
    ("start", "Ой, я же хотела спросить, как прошёл день."),
    ("video", "Ой, теперь картинка перевёрнута."),
    ("mouse", "Ой, подожди, я потеряла указатель."),
    ("spring", "Ой, как быстро здесь наступила весна!"),
    ("run", "Ой! Мы пробежали мимо двери!"),
    ("trip", "Ой! А я думала, что мы едем завтра."),
    ("cat", "Ой! У кота на носу маленькое пятнышко."),
    ("fit", "Ой! Ты подобрал все детали без подсказки!"),
    ("bottle", "Ой! Кажется, со стола что-то упало."),
    ("read", "Ой! Это ты прочитал всю книгу за вечер?"),
    ("sun", "Ой! Какой яркий свет у тебя за спиной."),
    ("wall", "Ой! А за стеной оказалась ещё одна комната."),
)

CHECK = (
    ("list", "Ой, тут ещё две строки под таблицей."),
    ("wait", "Ой, секундочку, я тебя не расслышала."),
    ("return", "Ой, вернись, пожалуйста, на страницу назад."),
    ("mist", "Ой, я нечаянно свернула это окно."),
    ("find", "Ой, нашла! Он прятался у самой двери."),
    ("lunch", "Ой, а ты успел пообедать?"),
    ("many", "Ой, я и не думала, что их так много."),
    ("paint", "Ой, тут краска ещё не высохла."),
    ("light", "Ой, давай я сделаю экран чуть темнее."),
    ("rain", "Ой, за окном опять пошёл дождь!"),
    ("card", "Ой, подожди, я же забыла про открытку."),
    ("edit", "Ой, у нас разные версии отчёта."),
    ("call", "Ой, я думала, это ты меня зовёшь."),
    ("lap", "Ой, мы уже бежим по второму кругу!"),
    ("chess", "Ой, а этот ход я совсем не заметила."),
    ("quiet", "Ой, как же здесь стало тихо."),
    ("join", "Ой, кажется, я нашла ещё два фрагмента."),
    ("late", "Ой, я ответила тебе слишком поздно?"),
    ("wrong", "Ой, это я нажала не на ту кнопку."),
    ("send", "Ой, в этом письме нет вложения."),
    ("noise", "Ой, а что это там упало?"),
    ("line", "Ой, я пропустила начало вопроса."),
    ("candle", "Ой, здесь совсем темно. Зажжём свечу?"),
    ("pink", "Ой, это же твой любимый цвет!"),
)


CONTROLS = (
    ("run", "calm", "Ой! Мы пробежали мимо двери!"),
    ("read", "calm", "Ой! Это ты прочитал всю книгу за вечер?"),
    ("wins", "joy", "Ха-ха, у нас получилось пройти без единой ошибки!"),
    ("catch", "playful", "Хи-хи, ну вот и попался, хитрец!"),
    ("almost", "playful", "Ой, я ведь тоже так умею!"),
    ("gift", "joy", "Ой, ты правда сделал это для меня? Спасибо!"),
    ("happy", "joy", "Ура! Осталось всего две клеточки!"),
    ("safe", "neutral", "Я всё проверила, можешь спокойно продолжать."),
    ("quote", "calm", "Ой, это слово написано с ошибкой."),
    ("literal", "calm", "Ой, я пропустила последнее слово. Сейчас найду."),
    ("mid", "calm", "Ничего страшного. Ой, я забыла выключить свет."),
)


def load_voice(base, folder):
    v = DesktopVoice(base, threads=1, calibrated=False)
    for name, cls in (
        ("profile", VoiceProfile),
        ("dialogue", Dialogue),
        ("expression", Expression),
        ("reactions", Reactions),
    ):
        profile = cls.load(folder / f"voice_{name}.npz", v.identity)
        if profile is None:
            raise ValueError(f"missing or incompatible voice {name}")
        setattr(v, name, profile)
    return v


def listen(folder, name, x):
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
        sf.write(folder / f"{name}.wav", np.pad(x, (0, 4800)), 24000)


def controls(voice, folder):
    outs = []
    for name, style, text in CONTROLS:
        both = []
        for switch in (False, True):
            voice.fluent = switch
            both.append(np.concatenate(list(voice.stream(text, style))))
        if both[0].shape != both[1].shape:
            raise ValueError("unexpected length change")
        lsb = int(np.abs(both[0].astype("i4") - both[1]).max())
        if lsb > 2:
            raise ValueError("unexpected signal change")
        outs.append({"name": name, "style": style, "text": text, "max_lsb": lsb})
        listen(folder, f"control-{name}", both[1])
    return outs


def run(args):
    n = verified_count(
        CHECK + tuple((k, t) for k, _, t in CONTROLS), args.source, args.reference
    )
    voice = load_voice(args.base, args.models)
    invariant = controls(voice, args.listen)
    trace = Trace(voice.synth)
    clock = Clock(voice.synth)
    judge = Judge()
    rows = {"plain": [], "expressive": []}
    state = {"style": "calm", "rate": 1.0, "expression": None}
    for i, (name, text) in enumerate(CHECK):
        for key in list(rows)[:: 1 if i % 2 == 0 else -1]:
            clock.records.clear()
            trace.intro = None
            voice.fluent = key == "expressive"
            x, times = synthesize(Turn(voice, state), text)
            intro = trace.intro
            if intro is None:
                raise ValueError(f"missing cue in {name}")
            _, spans, _ = clock.records[0]
            # Locate the middle of the predicted pause between the written
            # cue and the first content word in both conditions.
            at = float(spans[:2].sum() + 0.5 * spans[2:4].sum() + intro.shift)
            listen(args.listen, f"{name}-{key}", x)
            row = {
                "name": name,
                "text": text,
                "intro_frames": len(intro.mel),
                "cut": intro.cut,
                "junction": junction(x, at),
                **score(judge, text, x),
                **times,
            }
            rows[key].append(row)
        print(
            name,
            [(r[-1]["errors"], r[-1]["errors_220"]) for r in rows.values()],
            flush=True,
        )
    summary = {
        key: {
            **summarize(data),
            "oh_recognized": sum(r["hyp"].split()[:1] == ["ой"] for r in data),
            "oh_recognized_220": sum(r["hyp_220"].split()[:1] == ["ой"] for r in data),
            "late_if_started_immediately": sum(
                r["required_ms"] > r["first_ms"] + 0.01 for r in data
            ),
        }
        for key, data in rows.items()
    }
    report = {
        "source": voice.identity,
        "profiles": {
            k: digest(args.models / f"voice_{k}.npz")
            for k in ("profile", "dialogue", "reactions", "expression")
        },
        "training_rows_checked": n,
        "notes": "All 24 check texts were authored after development. Plain uses the entire trained gesture. Expressive uses its inhalation and cl15 for the spoken interjection. Eleven controls include two exclamations used during tuning. No recorded waveforms or playback. Both conditions use calm style at ordinary speed. The heading control test and 200 ms listening pad are excluded from the summary.",
        "threads": 1,
        "sample_rate": 24000,
        "controls": invariant,
        "summary": summary,
        "paired_junction": paired_marks(rows),
        "paired": paired(*rows.values()),
        "rows": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )
    print(
        json.dumps(
            {"summary": summary, "paired_junction": report["paired_junction"]}, indent=2
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--listen", type=Path)
    parser.add_argument(
        "--report", type=Path, default=Path("reports/voice_opening.json")
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
