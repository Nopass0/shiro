"""Слепая к координатам проверка длинных поручений на русском языке.

Здесь заранее известен распознанный текст подписей. Заголовки меняются
местами, и проверяющий отдельно сверяет множество точек по порядку строк.
"""

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from integrations.office.choices import Caption, Policy

# Именительный, винительный и родительный падеж.
WORDS = (
    ("Тариф", "тариф", "тарифа"),
    ("Тип заявки", "тип заявки", "типа заявки"),
    ("Ремонт", "ремонт", "ремонта"),
    ("Сегмент 02", "сегмент 02", "сегмента 02"),
    ("Сегмент 2", "сегмент 2", "сегмента 2"),
    ("Выручка", "выручку", "выручки"),
    ("Надбавка", "надбавку", "надбавки"),
    ("Ставка %", "ставку в процентах", "ставки в процентах"),
    ("Счёт ₽", "счёт в рублях", "счёта в рублях"),
    ("Счёт €", "счёт в евро", "счёта в евро"),
    ("Доплата", "доплату", "доплаты"),
    ("Бронирование", "бронирование", "бронирования"),
    ("Пункт выдачи", "пункт выдачи", "пункта выдачи"),
    ("Модель", "модель", "модели"),
    ("Максимум", "максимум", "максимума"),
    ("Регион", "регион", "региона"),
    ("Дежурство", "дежурство", "дежурства"),
    ("Остановка", "остановку", "остановки"),
)
# a и b обозначают выбранные поля, x обозначает исключения.
# Каждое подмножество содержит не менее двух заголовков.
REQUESTS = (
    "Сверь {a1}, но {x1} не отмечай",
    "{x0} не нужны, {a0} нужны",
    "Мне нужны {a0}, {x0} не нужны",
    "Не включай {x1}, просто отметь {a1}",
    "Учти {a1} без {x2}. Ещё добавь {b1}",
    "Сначала {x1} не бери. Потом выбери {a1}",
    "Нужны {a0} и {b0}. Исключи {x1}",
    "Сравни {a1}, {x1} исключи, затем добавь {b1}",
    "Пожалуйста, {x1} не трогай, а {a1} выдели",
    "Проверь {a1}. Мне не нужны {x0}",
    "Исключи {x1}, но проверь {a1} и {b1}",
    "Без {x2} пересчитай {a1}. {b1} тоже посчитай",
    "Пожалуйста, отметь {a1}, а {x1} пропусти",
    "{a1} выбери, {x1} не выбирай",
    "Исключи {x1}. Сверь {a1}. Учитывай {b1}",
    "Возьми {a1}, кроме {x2}. Затем {b1} добавь",
    "Сначала {a1} посчитай. Потом {x1} исключи",
    "Мне не нужны {x0}, зато нужны {a0}",
    "Только {a1}, пожалуйста. {x1} не бери",
    "Не {x1}, а {a1}. Ещё хочу {b1}",
)


def requests(seed, n):
    rng = random.Random(seed)
    for k, phrase in enumerate(REQUESTS):
        slots = ["a", "x"] + (["b"] if "{b" in phrase else [])
        for i in range(n):
            words = rng.sample(WORDS, 12)
            sizes = {s: 2 for s in slots}
            for _ in range(rng.randint(2 * len(slots), 10) - 2 * len(slots)):
                sizes[rng.choice(slots)] += 1
            fields = {}
            wanted = set()
            offset = 0
            for s, count in sizes.items():
                group = words[offset : offset + count]
                offset += count
                if s != "x":
                    wanted.update(w[0] for w in group)
                for case in range(3):
                    vs = [w[case].lower() for w in group]
                    fields[s + str(case)] = ", ".join(vs[:-1]) + " и " + vs[-1]
            command = phrase.format(**fields)
            command = command[0].upper() + command[1:]
            assert len(command) <= 220
            labels = [w[0] for w in words]
            rng.shuffle(labels)
            yield k, "present", command, labels, wanted
            if i % 5 == 0:
                absent = labels.copy()
                absent.remove(words[0][0])
                yield k, "absent", command, absent, set()
            elif i % 5 == 1:
                duplicate = [*labels, words[0][0]]
                yield k, "duplicate", command, duplicate, set()


def evaluate(path, samples):
    policy = Policy(path)
    times = []
    results = {k: Counter() for k in ("present", "absent", "duplicate")}
    cases = [Counter() for _ in REQUESTS]
    examples = {}
    for k, kind, command, labels, wanted in samples:
        candidates = [Caption(24, i * 20 + 16, w, 0.99) for i, w in enumerate(labels)]
        start = time.perf_counter_ns()
        response = policy.choose(candidates, command)
        times.append((time.perf_counter_ns() - start) / 1e6)
        hits = response["hits"]
        actual = {labels[(h["y"] - 16) // 20] for h in hits}
        if actual == wanted and len(hits) == len(wanted):
            reason = "exact"
        elif not hits:
            reason = "refused"
        elif actual - wanted:
            reason = "extra"
        else:
            reason = "partial"
        results[kind][reason] += 1
        cases[k][reason] += 1
        if reason != "exact" and reason not in examples:
            examples[reason] = {
                "command": command,
                "labels": labels,
                "wanted": sorted(wanted),
                "actual": sorted(actual),
                "reason": response["reason"],
            }
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "n": len(samples),
        "median_ms": round(float(np.median(times)), 3),
        "p95_ms": round(float(np.percentile(times, 95)), 3),
        "summary": results,
        "phrases": cases,
        "examples": examples,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=175360797)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--model", nargs=2, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    samples = list(requests(args.seed, args.count))
    digest = hashlib.sha256()
    for k, kind, query, labels, wanted in samples:
        digest.update(
            json.dumps([k, kind, query, labels, sorted(wanted)]).encode("ascii")
        )
    result = {
        "seed": args.seed,
        "count": args.count,
        "sha256": digest.hexdigest(),
        "templates": REQUESTS,
        "models": {},
    }
    for name, path in args.model:
        candidate = evaluate(Path(path), samples)
        result["models"][name] = candidate
        print(name, candidate["summary"], candidate["median_ms"], flush=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
