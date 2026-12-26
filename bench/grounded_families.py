"""Supplementary compositional checks created after the third source freeze.

All data are generated locally. They are a stress test of particular branches,
not an unseen conversation benchmark. No language model or planner is run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from shira import grounding
from shira.corpus import dialogue
from shira.language import clean


def cases(rng):
    n = rng.randrange(5, 10)
    returned, unit = rng.randrange(1, n), rng.randrange(11, 250)
    subject = rng.choice(["полотенец", "карандашей", "учебников", "дисков", "билетов"])
    buy = f"Купила {n} {subject} за {unit * n} рублей. Из них вернула {returned}."
    terms = rng.choice(
        ["Цена одинаковая.", "Все стоили одинаково.", "Все по одной цене."]
    )
    quantity = f"{buy} {terms} Какую сумму мне вернут?"
    history = [("user", quantity), ("assistant", "Я неправильно посчитала сумму.")]
    yield "refund_rub", quantity, [], ("integer", returned * unit)
    yield (
        "objects_left",
        f"Сколько {subject} останется?",
        history,
        ("integer", n - returned),
    )
    split = f"Раздели {unit * n} руб. поровну на {n} человек."
    yield "share_rub", split, [], ("integer", unit)
    yield "fee", f"{buy} {terms} Есть комиссия. Какую сумму вернут?", [], None
    yield "no_price_rule", f"{buy} Какую сумму вернут?", [], None
    yield "new_topic", "А сколько теперь останется времени?", history, None
    arrival = datetime(2031, 6, 12, rng.randrange(24), rng.randrange(60))
    travel = rng.randrange(11, 80)
    extra = rng.randrange(5, 50)
    extra_name = rng.choice(
        [
            ("подготовку", "Подготовка"),
            ("обед", "Обед"),
            ("регистрацию", "Регистрация"),
            ("осмотр", "Осмотр"),
            ("разминку", "Разминка"),
        ]
    )
    forecast = (
        f"К {arrival:%H:%M} нужно быть в зале. Планирую {travel} минут на дорогу "
        f"и {extra} минут на {extra_name[0]}. Во сколько выедем? Только время."
    )
    history = [("user", forecast), ("assistant", "В прошлый раз время не совпало.")]
    yield (
        "multi_stage",
        forecast,
        [],
        ("exact", (arrival - timedelta(minutes=travel + extra)).strftime("%H:%M")),
    )
    yield (
        "omit",
        f"{extra_name[1]} отменяется. Назови только время выхода.",
        history,
        ("exact", (arrival - timedelta(minutes=travel)).strftime("%H:%M")),
    )
    yield (
        "unrelated_omission",
        "Презентация отменяется. Назови время выхода.",
        history,
        None,
    )


def run(seed, count):
    rng = random.Random(seed)
    faq = list(dialogue())
    lookup = {
        clean(q): i for i, (_, _, examples, _) in enumerate(faq, 1) for q in examples
    }
    attempted = Counter()
    passed = Counter()
    wrong = Counter()
    abstain = Counter()
    sample = {}
    for _ in range(count):
        for name, q, h, target in cases(rng):
            attempted[name] += 1
            reply = grounding.decide(q, grounding.visible(h), faq, lookup)
            text = reply.text if reply else None
            if target is None:
                ok = text is None
            elif target[0] == "integer":
                m = re.search(r"\b\d+\b", text or "")
                ok = bool(m) and int(m[0]) == target[1]
            else:
                ok = text == target[1]
            if ok:
                passed[name] += 1
            else:
                (wrong if text else abstain)[name] += 1
                sample.setdefault(
                    name, {"request": q, "expected": target, "actual": text}
                )
    return {
        "design": "Template-based direct-decider checks. No claim of unseen free conversation.",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "grounding_sha256": hashlib.sha256(
            Path(grounding.__file__).read_bytes()
        ).hexdigest(),
        "seed": seed,
        "repeat": count,
        "attempted": dict(attempted),
        "passed": dict(passed),
        "wrong_answer": dict(wrong),
        "declined_target": dict(abstain),
        "examples": sample,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=39513)
    p.add_argument("--count", type=int, default=125)
    args = p.parse_args()
    result = run(args.seed, args.count)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf8")
    print(result)


if __name__ == "__main__":
    main()
