"""Paired waveform and timing checks for the optional Russian endings model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench.voice_challenge import canonical, verified_count
from bench.voice_clock import BASE, ROOT, digest
from bench.voice_diction import evaluate
from bench.voice_diction_data import PROMPTS
from bench.voice_opening import load_voice
from bench.voice_release_data import CUES
from shira.language import clean
from shira.mel_diction import Diction, spelling
from shira.mel_release import WORDS, Release, locate
from shira.mel_stress import lookup

CHECK = (
    (
        "края",
        (
            ("focused", "Считай три столбика от верхнего края."),
            ("neutral", "До правого края."),
            ("curious", "А сколько места останется у самого края?"),
            ("calm", "Осторожно отступи от края."),
            ("neutral", "Так мы дойдём до левого края."),
            ("focused", "Стрелка идёт от нижнего края."),
            ("curious", "Как насчёт другого края?"),
            ("serious", "Ты слишком близко от края."),
        ),
    ),
    (
        "начнём",
        (
            ("playful", "С загадки начнём?"),
            ("curious", "Ну что, с какой картинки начнём?"),
            ("focused", "С первого пункта и начнём."),
            ("neutral", "С какого письма начнём?"),
            ("calm", "Давай выдохнем и начнём."),
            ("joy", "Наконец мы начнём!"),
            ("focused", "С какой задачи начнём?"),
            ("neutral", "А с кого на этот раз начнём?"),
        ),
    ),
    (
        "искать",
        (
            ("curious", "Какой файл нужно искать?"),
            ("neutral", "Тут больше нечего искать."),
            ("playful", "Попробуй угадать, где его искать!"),
            ("focused", "Ты хочешь продолжить искать?"),
            ("calm", "Ты уже знаешь, что искать."),
            ("curious", "А где я буду тебя искать?"),
            ("focused", "Его придётся долго искать."),
            ("neutral", "Я сейчас покажу, как искать."),
        ),
    ),
    (
        "открытку",
        (
            ("calm", "А я нарисую тебе открытку."),
            ("neutral", "Ты ведь сохранил открытку?"),
            ("playful", "Смотри, мне прислали открытку!"),
            ("focused", "Сейчас подпишу эту открытку."),
            ("curious", "Кому отправить открытку?"),
            ("joy", "У меня получилось сделать открытку!"),
            ("neutral", "Найду красивую открытку."),
            ("serious", "Пока не отправляй открытку."),
        ),
    ),
    (
        "спешки",
        (
            ("focused", "Ещё раз проверю без спешки."),
            ("calm", "Ну вот, теперь без спешки."),
            ("neutral", "Оценим всё спокойно и без спешки."),
            ("curious", "Может, попробуем без спешки?"),
            ("neutral", "Без лишней спешки."),
            ("focused", "Здесь лучше работать без спешки."),
            ("serious", "Я не люблю спешки."),
            ("playful", "Покажешь мне ещё разок, без спешки?"),
        ),
    ),
    (
        "широ",
        (
            ("neutral", "На связи Широ."),
            ("playful", "Привет! Рада видеть тебя, я Широ."),
            ("calm", "Я Широ. Хочешь, я почитаю вслух?"),
            ("curious", "Тебе нравится моё имя Широ?"),
            ("joy", "А вот и я, Широ!"),
            ("focused", "Широ готова к работе."),
            ("neutral", "Просто называй меня Широ."),
            ("calm", "Меня зовут Широ, я твоя помощница."),
        ),
    ),
)


def cases():
    for term, rows in CHECK:
        for i, (style, text) in enumerate(rows):
            name = f"w{WORDS.index(term)}-{i}"
            state = {"style": style, "rate": 1.0, "expression": None}
            yield "check", name, clean(term), text, state


def run(args):
    prompts = list(cases())
    total = verified_count(
        [(name, text) for _, name, _, text, _ in prompts], args.source, args.reference
    )
    extra = tuple(PROMPTS) + tuple(text for _, lines in CUES for text in lines)
    if {canonical(t) for t in extra} & {canonical(row[3]) for row in prompts}:
        raise ValueError("second supplement overlaps evaluation")
    v = load_voice(args.base, args.models)
    v.front.readings = lookup(args.models / "voice_stress.bin")
    v.diction = Diction.load(args.models / "voice_diction.npz", v.identity)
    profile = Release.load(args.models / "voice_release.npz", v.identity)
    if v.front.readings is None or v.diction is None or profile is None:
        raise ValueError("missing compatible profiles")
    for _, name, word, text, _ in prompts:
        stressed = spelling(v.front.stress(text))
        if word not in {clean(w) for w, _, _ in locate(stressed)}:
            raise ValueError(f"skipped requested pronunciation in {name}: {stressed}")

    def set_profile(enabled):
        v.word_release = profile if enabled else None

    summary = evaluate(v, prompts, args.listen, "release", set_profile)
    report = {
        "source": v.identity,
        "profiles": {
            k: digest(args.models / f"voice_{k}.npz")
            for k in (
                "profile",
                "dialogue",
                "reactions",
                "expression",
                "diction",
                "release",
            )
        },
        "readings": digest(args.models / "voice_stress.bin"),
        "training_rows_checked": total,
        "supplement_checked": len(extra),
        "threads": 1,
        "sample_rate": 24000,
        "notes": "Eight unseen prompts for each known target word. T-One exact word hits capped at reference count. Both immediate playback and 220 ms of initial silence for ASR. Timing excludes listening padding. The recognizer cannot score stress or naturalness. No feedback from ASR at runtime.",
        **summary,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )
    print(json.dumps(summary["check"]["summary"], indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--listen", type=Path)
    p.add_argument("--report", type=Path, default=Path("reports/voice_release.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
