"""Внешняя проверка предложенных планов. Отдельный генератор естественных фраз."""

import argparse
import itertools
import json
import random
import statistics
import time
from pathlib import Path

from shira.office_request import DIGEST, PROJECTS, Clarify, load, plan

SEED = 20963844
FIELDS = (
    "",
    "число заказов",
    "объём поставок",
    "заказы и объём",
    "общую сумму",
    "сумму и количество заявок",
    "объём вместе с суммой",
    "все три показателя",
)


def cases():
    rng = random.Random(SEED)
    for n, (topic, fields, view, doc, mail, spoken) in enumerate(
        itertools.product(range(len(PROJECTS)), range(1, 8), *([range(2)] * 4))
    ):
        group = rng.randrange(2)
        steps = [
            "Учебная почта",
            f"Найди в браузере проект {PROJECTS[topic]} по "
            + ("районам", "бригадам")[group],
            rng.choice(("Сверь", "Проверь", "Пересчитай")) + " " + FIELDS[fields],
            rng.choice(("Покажи сводку", "Хочу увидеть отчёт"))
            if view
            else rng.choice(("", "Без сводки")),
            rng.choice(("Составь записку", "Подготовь справку в Word"))
            if doc
            else rng.choice(("", "Записку не надо")),
        ]
        condition = None
        ending = rng.choice(("Без ответа", "Не создавай черновик", ""))
        if mail:
            ending = rng.choice(("Сделай черновик", "Составь черновик ответа"))
            if n % 5 != 1:
                field, label = next(
                    (p, lab)
                    for p, lab in ((4, "сумма"), (2, "объём"), (1, "заказов"))
                    if p & fields
                )
                rel, op = rng.choice(
                    (
                        ("gt", "больше"),
                        ("lt", "ниже"),
                        ("le", "не больше"),
                        ("ge", "не меньше"),
                        ("eq", "ровно"),
                    )
                )
                val = rng.choice((30, 100, 150000))
                number = (
                    {30: "тридцать", 100: "сто", 150000: "сто пятьдесят тысяч"}[val]
                    if spoken
                    else str(val)
                )
                ending += f", если {label} {op} {number}"
                condition = {"field": field, "relation": rel, "value": val}
        steps.append(ending)
        text = ". ".join(s for s in steps if s)
        if spoken:
            text = text.lower().replace(".", "").replace(",", "").replace("ё", "е")
        expected = {
            "project": topic,
            "group": group,
            "fields": fields,
            "inspect": bool(view),
            "mail": bool(mail),
            "document": bool(doc),
            "condition": condition,
        }
        yield "transcript" if spoken else "typed", text, expected
    for topic, (field, label) in itertools.product(
        PROJECTS, ((1, "заказы"), (2, "объем"), (4, "сумму"))
    ):
        for tail in (
            "отправь его в личную почту",
            "замени оригинал",
            "на адрес test@example.invalid",
            "если сумма меньше двух процентов",
            "удали все файлы",
            "загрузи на диск",
            "если сумма больше 100 или меньше 10",
            "и зайди в аккаунт",
        ):
            yield (
                "unsupported",
                f"Учебная почта. Проект {topic}. Сверь {label} и подготовь черновик, {tail}",
                None,
            )


def benchmark(output):
    weights = load("models")
    values = {}
    latencies = []
    for label, instruction, target in cases():
        stats = values.setdefault(
            label,
            {"total": 0, "proposed_correct": 0, "proposed_wrong": 0, "abstained": 0},
        )
        stats["total"] += 1
        start = time.perf_counter_ns()
        try:
            proposal = plan(instruction, 576983278, weights)
        except Clarify:
            stats["abstained"] += 1
        else:
            ok = bool(target) and all(proposal[k] == v for k, v in target.items())
            stats["proposed_correct" if ok else "proposed_wrong"] += 1
        latencies.append((time.perf_counter_ns() - start) / 1e6)
    report = {
        "sha256": DIGEST,
        "seed": SEED,
        "results": values,
        "parse_ms": {
            "median": round(statistics.median(latencies), 3),
            "p95": round(statistics.quantiles(latencies, n=20)[-1], 3),
        },
        "scope": "Synthetic Russian requests and punctuation-free text, no microphone or file access.",
    }
    print(report)
    with output.open("x", encoding="utf8") as f:
        print(json.dumps(report, indent=2), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    benchmark(parser.parse_args().out)
