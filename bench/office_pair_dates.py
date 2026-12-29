"""Отдельный опыт с датой, которая может быть ключом или вспомогательным полем."""

import argparse
import hashlib
import json
import random
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import torch

from bench.office_calendar_policy import suggest as calendar
from bench.office_match_verify import SHA
from bench.office_pair_benchmark import classify
from bench.train_office_pair import HOLDOUT, train
from bench.train_office_pair import sample as original_sample
from integrations.office.matching import (
    WEIGHTS,
    candidates,
    choose,
    profile,
    read_weights,
    suggest,
)
from integrations.office.reconcile import Export

KINDS = (
    "iso",
    "local",
    "typed",
    "recent",
    "different",
    "serial",
    "partial",
    "article",
    "foreign",
    "fees",
    "permuted",
    "competing",
    "scrambled",
    "many",
    "duplicate",
    "no_dates",
)


def sample(rng, kind, held=False):
    n = rng.randint(10, 47) if not held else rng.randint(30, 108)
    m = 2 * n
    start = date(1994 if held else 2020, 1, 1) + timedelta(days=rng.randint(0, 2900))
    days = [start + timedelta(days=i) for i in rng.sample(range(300, 3400), m)]
    labels = (
        ("Период", "Дата", "Срок", "За день", "Смена", "День операции")
        if not held
        else ("Срез", "На дату", "Факт на", "По состоянию", "Открыто", "Закрыто")
    )
    if kind == "duplicate":
        days = [days[i % 2] for i in range(m)]
    numeric = kind in ("recent", "partial", "serial", "many", "duplicate", "permuted")
    amounts = [
        rng.randint(1, 800) if numeric else rng.randint(-2300, 120000) for _ in range(m)
    ]
    answers = []
    tables = []
    for side in range(2):
        order = list(range(n))
        if side and kind in ("partial", "competing", "fees"):
            order = order[: n // 2]
        if side and kind == "different":
            order = order[: n // 2] + list(range(n, n + n // 2))
        if side and kind == "foreign":
            order = list(range(n, m))
        rng.shuffle(order)
        dates = []
        for j in order:
            d = days[j]
            if kind in ("local", "recent"):
                v = d.strftime("%d.%m.%Y")
            elif kind == "typed" and side:
                v = d
            elif held and kind in ("fees", "permuted"):
                v = d.strftime("%Y/%m/%d")
            else:
                v = d.isoformat()
            dates.append(v)
        values = []
        for i in order:
            n0 = amounts[i] + (
                rng.choice((-10, 32, 983)) if side and rng.random() < 0.12 else 0
            )
            values.append(
                str(n0)
                if numeric
                else f"{n0 / 100:.2f}".replace(".", "," if not side else ".")
            )
        items = [
            ("key", rng.choice(labels), dates),
            (
                "amount",
                rng.choice(("Факт", "Значение", "Зачёт", "Приход", "Получено")),
                values,
            ),
        ]
        if kind == "no_dates":
            items[0] = ("key", "Договор", [f"ФР-{i:05d}" for i in order])
        if kind in ("competing", "article", "permuted"):
            # Второй осмысленный идентификатор. Ему отдаёт предпочтение
            # основной вариант, когда в подписи есть обозначение номера.
            items.append(
                (
                    "code",
                    "Артикул" if kind != "competing" else "Ссылка",
                    [f"П-{i * 7 + 3:05d}" for i in order],
                )
            )
        if kind == "fees":
            items.append(("other", "Выплаты", [str(amounts[j] % 93) for j in order]))
        if (
            kind in ("many", "serial", "fees", "different", "competing")
            or rng.random() < 0.5
        ):
            items.append(("other", "Строка", [str(j + 1) for j in range(len(order))]))
        if kind == "many":
            items.append(
                (
                    "other",
                    "Учтено на",
                    [(days[j] + timedelta(days=7)).isoformat() for j in order],
                )
            )
        if side and kind == "scrambled":
            rng.shuffle(items[1][2])
        for ix in range(rng.randint(1, 4)):
            vals = (
                [str(rng.randint(2, 15)) for _ in order]
                if rng.random() < 0.6
                else ["Т." + str(rng.randint(1, 7)) for _ in order]
            )
            items.append(("other", "Отдел " + str(ix + 1), vals))
        rng.shuffle(items)
        headers = [label for _, label, _ in items]
        rows = list(zip(*(col[2] for col in items), strict=True))
        tables.append(Export("", [], 0, "", headers, rows, None))
        key = "code" if kind in ("article", "permuted") else "key"
        answers.append(
            [next(i for i, c in enumerate(items) if c[0] == k) for k in [key, "amount"]]
        )
    if kind in ("foreign", "competing", "scrambled", "many", "duplicate", "fees"):
        answers = None
    return *tables, answers


def dated(a, b, keys):
    return min(a[keys[0]].rates[7], b[keys[1]].rates[7]) >= 0.95


def fallback(left, right, base, residual=None):
    initial = suggest(left, right, base)
    if initial:
        return initial
    a, b = profile(left), profile(right)
    k = list(candidates(left, right, a, b))
    days = [(key, v) for key, v in k if dated(a, b, key)]
    if not days:
        return None
    if residual is not None:
        key = choose(days, residual)
    elif len(days) == 1:
        key = days[0][0]
    else:
        key = None
    if key is None:
        return None
    # Возможны два равноправных регистра. Предпочтение оставляем оператору.
    if any(
        alt != key
        and x[-10] >= 0.49
        and max(a[alt[0]].rates[13], b[alt[1]].rates[13]) < 0.9
        and min(a[alt[0]].rates[3], b[alt[1]].rates[3]) < 0.8
        for alt, x in k
    ):
        return None
    opt = list(candidates(left, right, a, b, key))
    value = choose(opt, base["amounts"])
    if not value:
        return None
    for pair, v in opt:
        if pair == value and v[-4] < 0.6:
            return None
        if pair != value and v[-4] >= 0.5:
            return None
    return [list(t) for t in zip(key, value, strict=True)]


def dataset(seed, items):
    rng = random.Random(seed)
    out = []
    for i in range(items):
        kind = KINDS[i % len(KINDS)]
        left, right, answer = sample(rng, kind)
        a, b = profile(left), profile(right)
        batch = [
            (key, v) for key, v in candidates(left, right, a, b) if dated(a, b, key)
        ]
        if batch:
            target = tuple(pair[0] for pair in answer) if answer else None
            out.append((batch, target))
    return out


def report(seed, items, residual=None, held=False):
    base = read_weights()
    totals = {
        key: Counter()
        for key in ("base", "strict", "retrained", "calendar", "adjusted")
    }
    cases = {}
    swapped = 0
    rng = random.Random(seed)
    for i in range(items):
        kind = KINDS[i % len(KINDS)]
        left, right, wanted = sample(rng, kind, held)
        guess = suggest(left, right, base)
        approved = calendar(left, right, base, periods=True, adjusted=True)
        reverse = calendar(right, left, base, periods=True, adjusted=True)
        swapped += approved != (reverse[::-1] if reverse else None)
        for method, solution in [
            ("base", guess),
            ("calendar", calendar(left, right, base)),
            ("adjusted", approved),
            ("strict", fallback(left, right, base)),
            ("retrained", fallback(left, right, base, residual)),
        ]:
            status = (
                ("accepted" if wanted else "refused")
                if solution == wanted
                else "missed"
                if solution is None
                else "wrong"
            )
            totals[method][status] += 1
            cases.setdefault(kind, {}).setdefault(method, Counter())[status] += 1
    return {
        "seed": seed,
        "items": items,
        "totals": totals,
        "cases": cases,
        "swapped_inconsistent": swapped,
    }


def old_holdout():
    seed = 7458121
    size = 1600
    w = read_weights()
    cases = {}
    counts = Counter()
    for name, (left, right, keys, values) in original_sample(seed, size, HOLDOUT):
        expected = (
            [list(x) for x in zip(keys, values, strict=True)]
            if keys and values
            else None
        )
        out = calendar(left, right, w, periods=True, adjusted=True)
        message = classify(out, expected)
        cases.setdefault(name, Counter())[message] += 1
        counts[message] += 1
    return {"seed": seed, "items": size, "totals": counts, "cases": cases}


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--seed", type=int, default=802110)
    options = args.parse_args()
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA:
        raise RuntimeError("Нужны исходные веса")
    torch.set_num_threads(1)
    torch.manual_seed(options.seed)
    model, stats = train(
        dataset(options.seed, 1600), dataset(options.seed + 1, 480), 12
    )
    dev = report(options.seed + 2, 480, model)
    print(dev["totals"], flush=True)
    old = old_holdout()
    print(old["totals"], flush=True)
    held = report(options.seed + 1009, 1600, model, held=True)
    print(held["totals"], flush=True)
    result = {
        "seed": options.seed,
        "sha256": SHA,
        "training": stats,
        "dev": dev,
        "held": held,
        "original_test": old,
    }
    with options.out.open("x", encoding="utf8") as f:
        print(json.dumps(result, indent=2, ensure_ascii=False), file=f)
