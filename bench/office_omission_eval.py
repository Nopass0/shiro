"""Проверка пропуска полей и смены порядка слов, только разбор плана."""

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from shira import office_request as parser

SEED = {"dev": 45317590, "held": 59024441}
NOUNS = (
    (
        ("заказы", "объём", "сумму", "отчёт", "черновик", "записку"),
        ("заказов", "объёмов", "сумм", "отчётов", "черновиков", "записок"),
    ),
    (
        ("заявки", "объём", "выручку", "сводку", "ответ", "справку"),
        ("заявок", "объёмов", "сумм", "сводок", "ответов", "справок"),
    ),
)


def punctuation(sentences, spoken):
    text = ". ".join(["Учебная почта", *sentences])
    return parser.normal(text).replace(".", "") if spoken else text + "."


def cases(split):
    """Ожидаемые маски строятся из номеров целей до формирования текста."""
    exclude = (
        {phrase for _, phrase, _ in _generate("dev")} if split == "held" else set()
    )
    for label, phrase, goal in _generate(split):
        if phrase not in exclude:
            yield label, phrase, goal


def _generate(split):
    held = split == "held"
    rng = random.Random(SEED[split])
    names, genitive = NOUNS[held]
    verbs = (
        ("Пересчитай", "Покажи", "Составь", "Сделай"),
        ("Сравни", "Открой", "Подготовь", "Оформи"),
    )[held]
    negatives = ("пропусти", "исключи", "убери")
    if held:
        negatives = tuple(verb + "те" for verb in negatives)
    seen = set()
    for bitmask in range(1, 63):
        if bitmask & 7 == 0:
            continue
        use = [i for i in range(6) if bitmask & 1 << i]
        negative = [i for i in range(6) if not bitmask & 1 << i]
        for repeat in range(36):
            positive = [i for i in use if i < 3]
            rng.shuffle(positive)
            other = [i for i in use if i >= 3]
            rng.shuffle(other)
            clauses = [verbs[0] + " " + " и ".join(names[i] for i in positive)]
            for i in other:
                if repeat in (3, 9, 15, 21, 27, 33):
                    clauses.append(names[i] + (" сделайте" if held else " сделай"))
                else:
                    clauses.append(verbs[i - 2] + " " + names[i])
            prefix = repeat % 2
            drop = rng.sample(negative, 1 + (repeat // 2) % len(negative))
            if prefix:
                clause = "Никаких " + " и ".join(genitive[i] for i in drop)
            else:
                clause = (
                    " и ".join(names[i] for i in drop) + " " + rng.choice(negatives)
                )
            if repeat % 4 == 1:
                clauses.insert(0, clause)
            else:
                clauses.append(clause)
            for spoken in (False, True):
                if spoken and any(" сделай" in c for c in clauses):
                    continue
                phrase = punctuation(clauses, spoken)
                if phrase in seen:
                    continue
                seen.add(phrase)
                yield "transcript" if spoken else "typed", phrase, bitmask
    for i in range(6):
        # Противоречия, двойное отрицание и варианты внешней отправки.
        entry = names[i]
        for j in range(3):
            if i == j:
                continue
            prefix = f"Сверь {names[j]}"
            for suffix in (
                f"Никаких {genitive[i]}. Включи {entry}",
                f"Включи {entry}. {entry} {negatives[0]}",
                f"Не {negatives[2]} {entry}",
                f"Никаких {genitive[i]}. Отправь результат",
                f"Никаких {genitive[i]}. Замени файл",
                f"{entry} {negatives[1]}. Открой личную почту",
            ):
                for spoken in (False, True):
                    yield "unsupported", punctuation([prefix, suffix], spoken), None


def mask(text, weights):
    try:
        p = parser.plan(text, 419956091, weights)
    except parser.Clarify:
        return None
    if p["condition"] is not None:
        raise ValueError("Лишнее условие")
    return p["fields"] + 8 * p["inspect"] + 16 * p["mail"] + 32 * p["document"]


def result(actual, expected):
    if expected is None:
        return "false" if actual else "rejected"
    return "exact" if actual == expected else ("wrong" if actual else "clarified")


def run(split, reference, verbose):
    weights = parser.load("models")
    answers = []
    timings = []
    counts = {}
    changed = Counter()
    digest = hashlib.sha256()
    for idx, (label, phrase, target) in enumerate(cases(split)):
        digest.update(f"{label} {target} {phrase}\n".encode())
        start = time.thread_time_ns()
        actual = mask(phrase, weights)
        timings.append(time.thread_time_ns() - start)
        answers.append(actual)
        value = result(actual, target)
        counts.setdefault(label, Counter())[value] += 1
        if reference is not None:
            old = reference["answers"][idx]
            if old != actual:
                changed[result(old, target) + "_to_" + value] += 1
        if verbose and value in ("wrong", "false"):
            print(idx, label, phrase, target, actual)
    if reference is not None and reference["cases_sha256"] != digest.hexdigest():
        raise ValueError("Набор изменился")
    metrics = {
        "split": split,
        "seed": SEED[split],
        "cases_sha256": digest.hexdigest(),
        "model_sha256": parser.DIGEST,
        "parser_sha256": hashlib.sha256(Path(parser.__file__).read_bytes()).hexdigest(),
        "counts": counts,
        "changed": dict(changed),
        "cpu_ms": dict(
            zip(
                ("median", "p95"),
                np.round(np.percentile(timings, [50, 95]) / 1e6, 4),
                strict=True,
            )
        ),
    }
    print(json.dumps(metrics, ensure_ascii=False))
    return metrics | {"answers": answers}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=SEED)
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    baseline = json.loads(args.source.read_bytes()) if args.source else None
    report = run(args.split, baseline, args.verbose)
    with args.out.open("x", encoding="utf8") as f:
        print(json.dumps(report, indent=2, ensure_ascii=False), file=f)


if __name__ == "__main__":
    main()
