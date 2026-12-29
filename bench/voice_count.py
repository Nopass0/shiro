"""Check counted words in cl15 race commentary and ordinary Russian answers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

RACE = (
    ("start", "neutral", "Впереди шесть ворот."),
    ("ahead", "focused", "Осталось пять ворот."),
    ("four", "neutral", "Осталось четверо ворот."),
    ("three", "curious", "Ещё трое ворот."),
    ("two", "neutral", "Ещё двое ворот."),
    ("choice", "neutral", "После этих ворот выбираю янтарные."),
    ("choice2", "neutral", "После этих ворот выбираю бирюзовые."),
    ("half", "focused", "Половина ворот уже позади."),
    ("finish", "neutral", "Финиш! Все шесть ворот пройдены."),
    ("finish2", "neutral", "Финиш! Я прошла все шесть ворот!"),
    ("finish3", "joy", "Финиш! Все шесть ворот пройдены."),
    ("finish4", "joy", "Финиш! Я прошла все шесть ворот!"),
)
CHECK = (
    ("dm", "focused", "Мне осталось прочесть шесть писем."),
    ("birds", "curious", "Ты видишь шесть птиц на крыше?"),
    ("two", "neutral", "В этой корзине шесть яблок."),
    ("minutes", "neutral", "Дай мне ещё шесть минут."),
    ("cars", "calm", "За окном стояло шесть машин."),
    ("cubes", "focused", "Для моста нужно шесть блоков."),
    ("hours", "calm", "Я встану в шесть утра."),
    ("door", "surprised", "В доме целых шесть дверей?"),
    ("box", "playful", "И у всех шесть лапок!"),
    ("days", "serious", "Я ждала ответа шесть дней."),
    ("shift", "focused", "Передвинь фигуру на шесть клеток."),
    ("weeks", "neutral", "Ты вернулся через шесть недель."),
    ("rows", "curious", "Почему ты оставил только шесть строк?"),
    ("address", "focused", "Нашлось ровно шесть адресов."),
    ("flags", "neutral", "На башне шесть флагов."),
    ("words", "calm", "Запомни эти шесть слов."),
    ("park", "neutral", "Встретимся у главных ворот."),
    ("snow", "calm", "Возле ворот нет снега."),
    ("mileage", "curious", "Далеко отсюда до ворот?"),
    ("yard", "focused", "Проверь обе створки ворот."),
    ("building", "neutral", "Смотри, сколько ворот у крепости."),
    ("ball", "playful", "Мяч пролетел мимо ворот!"),
    ("window", "calm", "Окно напротив ворот открыто."),
    ("bus", "curious", "Автобус остановился у ворот школы?"),
)


def run():
    from bench.voice_challenge import verified_count
    from bench.voice_clock import BASE, ROOT
    from bench.voice_diction import evaluate
    from bench.voice_emphasis import active
    from bench.voice_questions import state
    from shira import mel_stress
    from shira.mel_clusters import Clusters

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--listen", type=Path)
    p.add_argument("--out", type=Path, default=Path("reports/voice_count.json"))
    args = p.parse_args()
    v = active(args.base, args.models)
    v.clusters = Clusters.load(args.models / "voice_clusters.npz", v.identity)
    if v.clusters is None or v.front.readings is None:
        raise ValueError("requires cl15 articulation profiles")
    items = []
    for group, lines in (("race", RACE), ("check", CHECK)):
        for i, (name, style, text) in enumerate(lines):
            target = "ворот" if "ворот" in text else "шесть"
            items.append(
                (
                    group,
                    group + "-" + name,
                    target,
                    text,
                    state(style, 0 if group == "race" else i),
                )
            )
    checked = verified_count(
        [(k, t) for g, k, _, t, _ in items if g != "race"],
        args.source,
        args.source / "cl15/report.json",
    )
    original = mel_stress.counted

    def activate(on):
        mel_stress.counted = original if on else (lambda *args: None)

    with patch.object(mel_stress, "counted", original):
        report = {
            "source": v.identity,
            "verification": checked,
            "notes": "Race lines include the same utterance in different modes. Separate ordinary utterances are checked against the original cl15 transcript list. T-One transcriptions do not identify stress. All turns are synthesized from unmarked text.",
            **evaluate(v, items, args.listen, "counted", activate),
        }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()
