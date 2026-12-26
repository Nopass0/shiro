"""Small compositional regression suite. No model files, dates or user data."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from shira import grounding
from shira.corpus import dialogue
from shira.language import clean


def trials(seed, count):
    rng = random.Random(seed)
    for _ in range(count):
        reference = datetime(2031, 3, 15, rng.randrange(24), rng.randrange(60))
        clock = reference.strftime("%H:%M")
        a, b, c = rng.randint(2, 95), rng.randint(1, 48), rng.randint(1, 58)
        early = (reference - timedelta(minutes=a + b)).strftime("%H:%M")
        later = (reference + timedelta(minutes=60 + c)).strftime("%H:%M")
        at = (reference - timedelta(minutes=c + b)).strftime("%H:%M")
        thing = rng.choice(["Урок", "Старт", "Приём", "Сбор", "Турнир", "Доклад"])
        motion = rng.choice(["бежать", "идти пешком", "ехать", "добираться", "плыть"])
        q = f"{thing} в {clock}, {motion} {a} мин. Хочу прийти на {b} мин раньше. Когда выйти? Только время."
        trail = [("user", q), ("assistant", early)]
        yield "schedule", q, [], early
        yield (
            "replace",
            f"Уточняю, путь занимает {c} минут. Когда теперь выезжать? Только время.",
            trail,
            at,
        )
        yield (
            "independent",
            f"{thing} начнётся в {clock} и продлится 1 ч {c} мин. Когда он закончится? Только время.",
            trail,
            later,
        )
        yield (
            "negative",
            f"А теперь объясни, как приготовить завтрак за {a} минут?",
            trail,
            None,
        )
        yield (
            "negative",
            f"Выбираю между {clock} и {rng.randrange(24):02d}:00. Ехать {a} минут. Когда выйти?",
            [],
            None,
        )
        yield (
            "negative",
            f"Поставь таймер на {a} мин и напомни, когда выходить к {clock}.",
            [],
            None,
        )
        yield (
            "negative",
            f"Сейчас {rng.randrange(24, 99)}:{c:02d}. Какое время будет через {a} минут?",
            [],
            None,
        )
        yield (
            "negative",
            f"Как убедиться, что в письме после {a} правок нет ошибок?",
            [],
            None,
        )
        yield (
            "negative",
            f"Прочитала {b} страниц, там есть цитата «Ты человек или программа?». Объясни её.",
            [],
            None,
        )
        yield "negative", f"Открой {b} документов, покажи кнопку «Отправить».", [], None


def run(seed=48371, count=200):
    faq = list(dialogue())
    lookup = {clean(q): i for i, (_, _, turns, _) in enumerate(faq, 1) for q in turns}
    tried = Counter()
    passed = Counter()
    wrong = Counter()
    wall = []
    sample = []
    for label, text, history, gold in trials(seed, count):
        start = time.perf_counter_ns()
        result = grounding.decide(text, history, faq, lookup)
        wall.append((time.perf_counter_ns() - start) / 1000)
        prediction = result.text if result else None
        tried[label] += 1
        if prediction == gold:
            passed[label] += 1
        else:
            wrong[label] += int(prediction is not None)
            if len(sample) < 4:
                sample.append({"text": text, "gold": gold, "prediction": prediction})
    return {
        "script_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": seed,
        "count": count,
        "tried": dict(tried),
        "passed": dict(passed),
        "incorrect_nonempty": dict(wrong),
        "p50_us": round(statistics.median(wall), 2),
        "p95_us": round(float(np.percentile(wall, 95)), 2),
        "examples": sample,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    stats = run()
    args.out.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", "utf8")
    print(stats)


if __name__ == "__main__":
    main()
