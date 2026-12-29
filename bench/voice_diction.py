"""Word-level checks for Russian consonant and vowel sequences on cl15."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench.voice_articulation import synthesize
from bench.voice_challenge import (
    Judge,
    canonical,
    paired,
    score,
    summarize,
    verified_count,
)
from bench.voice_clock import BASE, ROOT, digest
from bench.voice_diction_data import PROMPTS
from bench.voice_expression_eval import Turn, events
from bench.voice_opening import listen, load_voice
from shira.language import clean
from shira.mel_diction import Diction, spelling

PROBES = {
    "puzzle-3": "сверю",
    "puzzle-4": "маяк",
    "recovery-1": "сверю",
}

KNOWN = (
    ("report", "calm", "отчёта", "Ой, у нас разные версии отчёта."),
    ("copies", "focused", "отчёта", "Я открыла обе версии отчёта."),
    ("queen", "neutral", "ферзь", "Ферзь в центре доски."),
)

CHECK = (
    ("stamp", "neutral", "сверю", "Сверю дату на первой странице."),
    ("months", "calm", "сверю", "Сверю май с апрелем и покажу итог."),
    ("names", "focused", "сверю", "Сверю все имена по очереди."),
    ("weights", "serious", "сверю", "Сверю значения по всем трём столбцам."),
    ("season", "neutral", "сверю", "Сверю результаты за прошлую осень."),
    ("order", "focused", "сверю", "Сверю эти цифры на бумаге."),
    ("size", "playful", "сверю", "Сверю размеры, вдруг мы угадали!"),
    ("hint", "curious", "сверю", "Сверю рисунки. Что тут поменялось?"),
    ("dawn", "neutral", "маяк", "На рассвете за дымкой появился маяк."),
    ("here", "joy", "маяк", "А вот и старый добрый маяк!"),
    ("calm", "calm", "маяк", "Потом я нарисую лодку и маяк."),
    ("far", "curious", "маяк", "Ты случайно не видишь там маяк?"),
    ("puzzle", "neutral", "маяк", "У меня на картинке красный маяк."),
    ("ours", "playful", "маяк", "И прямо рядом с домом наш маяк!"),
    ("cape", "neutral", "маяк", "Путники долго смотрели на маяк."),
    ("dot", "focused", "маяк", "Отдельной точкой обозначу новый маяк."),
    ("attack", "neutral", "ферзь", "Ферзь угрожает чёрному королю."),
    ("piece", "curious", "ферзь", "Как сюда попал наш ферзь?"),
    ("move", "calm", "ферзь", "Твой ферзь может отступить на два поля."),
    ("defend", "serious", "ферзь", "Белый ферзь защищает пешку."),
    ("player", "neutral", "ферзь", "У соперника остался один ферзь."),
    ("trade", "playful", "ферзь", "Ферзь дороже ладьи, помнишь?"),
    ("open", "focused", "ферзь", "Напротив короля стоит ферзь."),
    ("end", "curious", "ферзь", "А этот ферзь откуда?"),
    ("save", "neutral", "отчёта", "У нас есть черновик отчёта."),
    ("close", "calm", "отчёта", "Можно закрыть предыдущую копию отчёта."),
    ("attach", "focused", "отчёта", "Прикреплю к письму новый вариант отчёта."),
    ("due", "serious", "отчёта", "Проверь срок сдачи отчёта."),
    ("last", "neutral", "отчёта", "Подпись будет в самом конце отчёта."),
    ("print", "focused", "отчёта", "Осталось собрать страницы годового отчёта."),
    ("fresh", "playful", "отчёта", "Я всё же нашла оба отчёта!"),
    ("sheet", "curious", "отчёта", "Какие нужны данные для нового отчёта?"),
    ("handle", "neutral", "окна", "У меня есть снимок у этого окна."),
    ("tune", "focused", "окна", "Немного уменьшу высоту окна."),
    ("beach", "calm", "берега", "Мы сели на песок у самого берега."),
    ("map", "neutral", "острова", "Мне пригодится карта острова."),
    ("pitch", "focused", "письма", "Здесь пропала тема письма."),
    ("mail", "serious", "письма", "Нужен перевод заголовка из последнего письма."),
    ("corner", "focused", "края", "Я выделю полосу вдоль нижнего края."),
    ("distance", "neutral", "края", "До самого края оставался один шаг."),
)


def cases(folder):
    for name, _, _, text, state in events(folder):
        if name in PROBES:
            yield "development", name, PROBES[name], text, state
    for name, style, key, text in KNOWN:
        state = {"style": style, "rate": 1.0, "expression": None}
        yield "development", name, clean(key), text, state
    for name, style, key, text in CHECK:
        state = {"style": style, "rate": 1.0, "expression": None}
        yield "check", name, clean(key), text, state


def evaluate(voice, prompts, folder, candidate, set_profile):
    """Paired in-order synthesis with alternating execution order."""
    judge = Judge()
    summary = {}
    for part in dict.fromkeys(p[0] for p in prompts):
        rows = {"previous": [], candidate: []}
        for i, (group, name, word, text, state) in enumerate(prompts):
            if group != part:
                continue
            for label in list(rows)[:: 1 if i % 2 == 0 else -1]:
                set_profile(label == candidate)
                source = voice.front.stress(text)
                spoken = spelling(source) if voice.diction is not None else source
                x, times = synthesize(Turn(voice, state), text)
                listen(folder, f"{name}-{label}", x)
                row = score(judge, text, x)

                expected = clean(text).split().count(word)

                rows[label].append(
                    {
                        "case": name,
                        "text": text,
                        "style": state["style"],
                        "word": word,
                        "expected": expected,
                        "hits": min(expected, row["hyp"].split().count(word)),
                        "hits_220": min(expected, row["hyp_220"].split().count(word)),
                        "spoken": spoken,
                        **row,
                        **times,
                    }
                )
            print(
                part,
                name,
                [(r[-1]["errors"], r[-1]["errors_220"]) for r in rows.values()],
                flush=True,
            )
        summary[part] = {
            "summary": {
                label: {
                    **summarize(data),
                    **{
                        key: sum(r[key] for r in data)
                        for key in ("expected", "hits", "hits_220")
                    },
                    "words_of_interest": {
                        word: {
                            field: sum(r[field] for r in data if r["word"] == word)
                            for field in ("expected", "hits", "hits_220")
                        }
                        for word in sorted({r["word"] for r in data})
                    },
                    "late_if_started_immediately": sum(
                        r["required_ms"] > r["first_ms"] + 0.01 for r in data
                    ),
                    "unchanged_text": sum(
                        r["spoken"] == a["spoken"]
                        for r, a in zip(data, rows["previous"], strict=True)
                    ),
                }
                for label, data in rows.items()
            },
            "paired": paired(*rows.values()),
            "rows": rows,
        }
    return summary


def run(args):
    prompts = list(cases(args.models))
    total = verified_count(
        [(name, text) for _, name, _, text, _ in prompts], args.source, args.reference
    )
    if {canonical(line) for line in PROMPTS} & {canonical(p[3]) for p in prompts}:
        raise ValueError("pronunciation data overlaps evaluation")
    voice = load_voice(args.base, args.models)
    profile = Diction.load(args.models / "voice_diction.npz", voice.identity)
    if profile is None:
        raise ValueError("missing or incompatible diction profile")

    def set_profile(enabled):
        voice.diction = profile if enabled else None

    summary = evaluate(voice, prompts, args.listen, "diction", set_profile)
    report = {
        "source": voice.identity,
        "profiles": {
            k: digest(args.models / f"voice_{k}.npz")
            for k in ("profile", "dialogue", "reactions", "expression", "diction")
        },
        "training_rows_checked": total,
        "supplement_checked": len(PROMPTS),
        "notes": "Six development prompts and 40 held-out utterances of known words. Check uses fixed styles. Capped number of exact keyword matches in T-One transcription at offsets 0 and 220 ms. A failure to transcribe a particular word can also be a recognizer error. Accent correctness requires a human listener. No ASR feedback during playback.",
        "threads": 1,
        "sample_rate": 24000,
        **summary,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )
    print(
        json.dumps({key: group["summary"] for key, group in summary.items()}, indent=2)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--listen", type=Path)
    parser.add_argument(
        "--report", type=Path, default=Path("reports/voice_diction.json")
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
