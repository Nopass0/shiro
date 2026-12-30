"""Measure open-syllable terminal cardinals after the full cl15 vocoder.

The calibration panel and the first transfer panel were used for selection.
The last panel adds unfamiliar prefixes, shuffled digits and speaking rates.
The two time offsets are views of one utterance, not independent examples.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from bench.voice_numbers import (
    ROOT,
    SOURCE,
    STYLES,
    Judge,
    assess,
    prompts,
    render,
    report,
    save,
)

DEVELOPMENT = (
    "В этой строке вижу {}.",
    "Моя попытка номер {}.",
    "Давай откроем страницу {}.",
    "Теперь получилось {}!",
    "Слева на табличке {}.",
    "Сохранила документ под номером {}.",
    "Нам надо успеть в кабинет {}.",
    "Это же {}!",
    "Сейчас у тебя {}.",
    "Загорается число {}.",
    "Я бы выбрала {}.",
    "Да, здесь написано {}!",
    "Перепроверила, правильный ответ {}.",
    "Вот и наш автобус, номер {}.",
    "В прошлый раз было {}.",
    "На кольце стоит отметка {}.",
)
TRANSFER = (
    "Выделю в списке строку {}.",
    "Осталось совсем чуть-чуть, уже {}!",
    "Нужная клетка находится в ряду {}.",
    "Билет до окна номер {}.",
    "Посмотри на столбец {}.",
    "Тот самый дом на углу, номер {}.",
    "Итого у нас {}.",
    "Нашла нужный фрагмент на странице {}.",
    "Тогда выбираю ответ {}.",
    "Разница между ними ровно {}.",
    "Подсветила ячейку {}.",
    "Мы же договаривались про {}!",
    "Попробую перейти на уровень {}.",
    "По почте пришло ещё {}.",
    "Ух ты, за один ход сразу {}!",
    "Перейдём к вопросу под номером {}.",
)


def panel(name):
    if name == "calibration":
        return {k: v for k, v in prompts("grid").items() if k[-1] in "23"}
    if name == "selection":
        return {
            f"{i:02}_{u}": (
                text.format(10 * ((3 * i + u) % 8 + 2) + u),
                {"style": STYLES[(5 * i + i // 8 + u) % 8]},
            )
            for i, text in enumerate(DEVELOPMENT)
            for u in (2, 3)
        }
    if name == "transfer":
        return {
            f"{i:02}_{u}": (
                text.format(10 * ((5 * i + 3 * u) % 8 + 2) + u),
                {
                    "style": STYLES[(3 * i + i // 8 + 5 * u) % 8],
                    "rate": (0.88, 1.0, 1.08, 1.18)[(i + i // 4 + u) % 4],
                },
            )
            for i, text in enumerate(TRANSFER)
            for u in (2, 3)
        }
    raise ValueError("unknown units panel")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/voice_units.json"))
    args = parser.parse_args()
    summary = {"source": SOURCE, "threads": 1, "block": 64}
    groups = ("calibration", "selection", "transfer")
    for g in groups:
        render(args.base, args.source, g, args.work / g, cases=panel(g))
    judge = Judge()
    for g in groups:
        row = assess(g, args.work / g, judge, cases=panel(g))
        summary[g] = report(row, g)
        if summary[g]["changed"] != len(panel(g)):
            raise ValueError("expected only terminal two-part cardinals")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, summary)


if __name__ == "__main__":
    main()
