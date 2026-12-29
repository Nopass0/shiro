"""Paired audio and reading checks for selected ambiguous Russian words.

A plus in a reference marks exactly the target vowel. Remove all labels before
calling the text frontend and evaluate tokens by position, not by substring.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from bench.voice_challenge import verified_count
from bench.voice_clock import BASE, ROOT
from bench.voice_diction import evaluate
from bench.voice_emphasis import active
from bench.voice_questions import state
from shira.mel_clusters import Clusters
from shira.mel_diction import spelling

DEV = (
    ("row", "focused", "Покажи, с какой строк+и начинать проверку?"),
    ("sky", "curious", "Ты видел, какого цв+ета небо за окном?"),
    ("tool", "focused", "Нужна железная кирк+а."),
    ("lock", "neutral", "Вставь ключ в зам+ок."),
    ("chest", "playful", "Там сто+ит сундук."),
    ("pair", "neutral", "Мы выбрали два разных +адреса."),
)
CHECK = (
    ("label", "focused", "Я выделю номер верхней строк+и."),
    ("table", "neutral", "Давай начнём с пустой строк+и."),
    ("side", "calm", "Попробуй зайти с противоположной сторон+ы."),
    ("shadow", "surprised", "Как же ты догадался, какого цв+ета тень?"),
    ("dress", "curious", "Может, выбрать платье другого цв+ета?"),
    ("day", "neutral", "Какого числ+а мне зайти за тобой?"),
    (
        "account",
        "focused",
        "Не хватает номера нового сч+ёта.",
    ),
    ("say", "serious", "Я почти не слышу твоего г+олоса."),
    ("quote", "calm", "Без этого сл+ова смысл изменится."),
    ("two", "focused", "Здесь отмечены два соседних п+оля."),
    ("three", "neutral", "Нашлось три похожих письм+а."),
    ("four", "focused", "Я закрою четыре лишних окн+а."),
    ("water", "playful", "Захвати с собой немного вод+ы."),
    ("peak", "curious", "Видишь тропу на склоне гор+ы?"),
    ("cliff", "focused", "Не прыгай с этой гор+ы!"),
    ("river", "calm", "Мы уже на другом берегу рек+и."),
    ("cave", "focused", "Разбей кирк+ой блок перед собой."),
    ("metal", "joy", "У нас теперь есть алмазная кирк+а!"),
    ("rock", "playful", "Пора бы сделать кирк+у покрепче."),
    ("hinge", "serious", "Проверь навесной зам+ок на ящике."),
    ("lost", "curious", "Может, это ключ от замк+а?"),
    ("tower", "focused", "Рядом с маяком сто+ит башня."),
    ("pawn", "curious", "На какой клетке сто+ит пешка?"),
    ("horse", "surprised", "А почему твой конь сто+ит слева?"),
)
CONTROLS = (
    "Ты видишь все цвет+а?",
    "Нам нужны другие цвет+а.",
    "Впиши эти ч+исла.",
    "Все стр+оки на месте.",
    "Где остальные стр+оки?",
    "Закрой ненужные +окна.",
    "А там сверкали +окна.",
    "Он прислал новые п+исьма.",
    "Разные голос+а звучали одновременно.",
    "Слышишь их голос+а?",
    "Проверь ещё раз все адрес+а.",
    "Не знаешь эти слов+а?",
    "С той высоты видны г+оры.",
    "Сверху видны р+еки и озёра.",
    "Далёкие з+емли манят.",
    "У этой сказки есть з+амок и принцесса.",
    "Огромный з+амок высится над рекой.",
    "Старинная к+ирка стоит на площади.",
    "Этот шлем ст+оит пять монет.",
    "Как думаешь, ст+оит идти дальше?",
    "Сколько это ст+оит?",
    "Тут ст+оит подождать.",
    "Когда ст+оит брать ферзя?",
    "Нам ст+оит поговорить.",
)
TOKEN = re.compile(r"[а-яё+]+")


def target(ref):
    words = TOKEN.findall(ref.casefold())
    (at,) = [j for j, w in enumerate(words) if "+" in w]
    return at, words[at].replace("+ё", "ё")


def prompts():
    for group, data in (("development", DEV), ("check", CHECK)):
        for i, (key, style, ref) in enumerate(data):
            _, word = target(ref)
            yield (
                group,
                key,
                word.replace("+", "").replace("ё", "е"),
                ref.replace("+", "").replace("ё", "е"),
                state(style, i),
            )


def inspect(front):
    report = {}
    for mode in ("previous", "agreement"):
        front.contextual = mode == "agreement"
        all_rows = {}
        for name, refs in (
            ("development", [r[-1] for r in DEV]),
            ("check", [r[-1] for r in CHECK]),
            ("controls", CONTROLS),
        ):
            rows = []
            for ref in refs:
                idx, word = target(ref)
                text = ref.replace("+", "").replace("ё", "е")
                heard = spelling(front.stress(text))
                guess = TOKEN.findall(heard)[idx]
                rows.append(
                    {
                        "text": text,
                        "expected": word,
                        "predicted": guess,
                        "correct": guess == word,
                    }
                )
            all_rows[name] = {
                "rows": rows,
                "correct": sum(x["correct"] for x in rows),
                "total": len(rows),
            }
        times = []
        for _ in range(10):
            for group in all_rows.values():
                for row in group["rows"]:
                    start = time.thread_time_ns()
                    front.stress(row["text"])
                    times.append((time.thread_time_ns() - start) * 1e-3)
        report[mode] = dict(
            timing_us=np.percentile(times, [50, 95]).round(2).tolist(), **all_rows
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--listen", type=Path)
    parser.add_argument(
        "--out", type=Path, default=Path("reports/voice_agreement.json")
    )
    args = parser.parse_args()
    voice = active(args.base, args.models)
    voice.clusters = Clusters.load(args.models / "voice_clusters.npz", voice.identity)
    if voice.clusters is None or voice.front.readings is None:
        raise ValueError("cl15 and Russian stress profile required")
    checks = inspect(voice.front)
    for mode, values in checks.items():
        print(
            mode,
            [
                (k, v["correct"], v["total"])
                for k, v in values.items()
                if k != "timing_us"
            ],
            flush=True,
        )
    items = list(prompts())
    checked = verified_count(
        [(k, t) for _, k, _, t, _ in items],
        args.source,
        args.source / "cl15/report.json",
    )

    def toggle(enabled):
        voice.front.contextual = enabled

    report = {
        "notes": "Authored reading probes and short paired speech, no stress labels sent to the model. Transcriptions do not check stress. Expected readings cover specific contexts, not unrestricted Russian.",
        "source": voice.identity,
        "training_rows_checked": checked,
        "readings": checks,
        **evaluate(voice, items, args.listen, "agreement", toggle),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
