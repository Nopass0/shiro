"""Полный расчёт подсказки вне клиента по тем же профилям и весам."""

import argparse
import base64
import gc
import hashlib
import json
import platform
import random
import statistics
import time
from dataclasses import replace
from pathlib import Path

from bench.office_overlap import adaptive
from bench.office_overlap_reference import aligned, candidates, suggest
from integrations.office.matching import (
    WEIGHTS,
    choose,
    features,
    indices,
    profile,
    read_weights,
)
from integrations.office.reconcile import load, quantity
from integrations.office.totals import Invalid


def amount(value):
    """Частный случай AMOUNT для 1–13 цифр ASCII без единиц и пробелов."""
    if type(value) is str and len(value) <= 13 and value.isascii() and value.isdigit():
        return int(value) * 100
    try:
        return quantity(value)[0]
    except Invalid:
        return None


def selected_values(left, right, a, b, columns):
    """Сохраняем выборку и порядок aligned, читаем лишь столбцы-кандидаты."""
    shared = sorted(a.unique.keys() & b.unique.keys())
    sample = [shared[i] for i in indices(len(shared))]
    result = []
    for table, key, subset in zip((left, right), (a, b), columns, strict=True):
        rows = [table.rows[key.unique[k]] for k in sample]
        result.append({j: [amount(row[j]) for row in rows] for j, _, _ in subset})
    return result


def proposed(left, right, a, b, keys=None, *, selective=False):
    def include(side, j, col):
        if keys is None:
            return col.rates[0] >= 0.5
        return j != keys[side] and col.unit is not None and col.rates[3] >= 0.8

    cols = [
        [
            (i, t, replace(t, unique={}))
            for i, t in enumerate(group)
            if include(side, i, t)
        ]
        for side, group in enumerate((a, b))
    ]
    if not all(cols):
        return
    intersections = adaptive(*([x.unique for _, x, _ in group] for group in cols))
    numbers = None
    if keys:
        pair = a[keys[0]], b[keys[1]]
        numbers = (
            selected_values(left, right, *pair, cols)
            if selective
            else aligned(left, right, *pair)
        )
    options = []
    for (i, real_a, empty_a), counts in zip(cols[0], intersections, strict=True):
        for (j, real_b, empty_b), n in zip(cols[1], counts, strict=True):
            ma, mb = len(real_a.unique), len(real_b.unique)
            overlap = (n / max(ma, mb, 1), n / max(min(ma, mb), 1), min(1, n / 8))
            if keys:
                if real_a.unit and real_b.unit and real_a.unit != real_b.unit:
                    continue
            elif overlap[2] < 0.375 or overlap[0] < 0.35:
                continue
            series = (numbers[0][i], numbers[1][j]) if numbers else None
            v = features(empty_a, empty_b, series)
            if keys and (v[-2] < 0.375 or v[-1] < 0.7):
                continue
            options.append(((i, j), (*v[:-10], *overlap, *v[-7:])))
    ranks = [
        (idx, sorted((v[idx] for _, v in options), reverse=True)[:2])
        for idx in (0, 3, 13, -10, -4, -3)
    ]
    for pair, v in options:
        delta = tuple(
            v[idx]
            - (maxima[1] if len(maxima) > 1 and v[idx] == maxima[0] else maxima[0])
            for idx, maxima in ranks
        )
        yield pair, (*delta, *v)


def fast(left, right, weights, *, selective=False):
    a, b = profile(left), profile(right)
    keys = choose(proposed(left, right, a, b), weights["keys"])
    if keys is None:
        return None
    options = dict(proposed(left, right, a, b, keys, selective=selective))
    amounts = choose(options.items(), weights["amounts"])
    if amounts is None or options[amounts][-4] < 0.4:
        return None
    if any(k != amounts and v[-4] >= 0.6 for k, v in options.items()):
        return None
    return [list(row) for row in zip(keys, amounts, strict=True)]


def selective(left, right, weights):
    if min(len(left.headers), len(right.headers)) < 6:
        return suggest(left, right, weights)
    return fast(left, right, weights, selective=True)


def compare(left, right, model):
    a, b = profile(left), profile(right)
    options = list(candidates(left, right, a, b))
    if options != list(proposed(left, right, a, b)):
        raise ValueError("Различаются признаки ключевых колонок")
    keys = choose(options, model["keys"])
    if not keys:
        return len(options), 0
    value = list(candidates(left, right, a, b, keys))
    if value != list(proposed(left, right, a, b, keys)):
        raise ValueError("Различаются признаки показателей")
    if value != list(proposed(left, right, a, b, keys, selective=True)):
        raise ValueError("Изменились признаки при выборочном чтении")
    return len(options), len(value)


def inputs(rows, columns, kind, seed):
    # Ограничения каждого входа сохраняются, включая один МиБ у CSV.
    rng = random.Random(seed)
    tables = []
    for side in (0, 1):
        order = list(range(rows))
        rng.shuffle(order)
        names = ["Номер", "Сумма, ₽"] + ["Прочее " + str(j) for j in range(columns - 2)]
        lines = [";".join(names)]
        for i in order:
            key = f"X{i:04d}"
            amount = str(195 * i + 93 + int(side and i % 27 == 1))
            if kind == "random":
                extra = [f"{rng.randrange(100_000):05d}" for _ in names[2:]]
            elif kind == "copies":
                extra = [key for _ in names[2:]]
            elif kind == "none":
                extra = [f"{side}{j:02d}{i:04d}" for j in range(columns - 2)]
            elif kind == "dates":
                extra = [f"{1 + i % 28:02d}.02.2024" for _ in names[2:]]
            else:
                raise ValueError(kind)
            lines.append(";".join([key, amount, *extra]))
        raw = "\n".join(lines).encode()
        item = {
            "kind": "csv",
            "sheet": 0,
            "encoding": "auto",
            "separator": ";",
            "data": base64.b64encode(raw).decode(),
        }
        tables.append((load(item), len(raw)))
    return tables


def run(seed=993024, repeats=6):
    from bench.train_office_pair import HOLDOUT, sample

    model = read_weights()
    timing = []
    rng = random.Random(seed)
    verified = [0, 0]
    for rows, cols in [(20, 4), (500, 12), (2300, 40)]:
        for shape in ("random", "copies", "none", "dates"):
            t = inputs(rows, cols, shape, rng.randint(0, 2**32 - 1))
            a, b = [f for f, _ in t]
            check = compare(a, b, model)
            original = [suggest, fast, selective]
            results = {k.__name__: [] for k in original}
            for repeat in range(repeats):
                offset = repeat % 3
                methods = original[offset:] + original[:offset]
                if repeat % 2:
                    methods.reverse()
                answers = []
                for method in methods:
                    gc.collect()
                    start = time.process_time_ns()
                    actual = method(a, b, model)
                    ms = (time.process_time_ns() - start) / 1e6
                    results[method.__name__].append(ms)
                    answers.append(actual)
                if answers[0] != answers[1] or answers[0] != answers[2]:
                    raise ValueError("Изменился выбранный набор колонок")
            times = {k: round(statistics.median(v), 3) for k, v in results.items()}
            info = {
                "rows": rows,
                "columns": cols,
                "shape": shape,
                "bytes": [v for _, v in t],
                "choice": actual,
                "candidate_counts": check,
                "median_cpu_ms": times,
                "factor": round(times["suggest"] / times["fast"], 3),
                "selective_factor": round(times["suggest"] / times["selective"], 3),
            }
            timing.append(info)
            print(info, flush=True)
    samples = 1600
    for _, (a, b, _, _) in sample(seed + 1, samples, HOLDOUT):
        counts = compare(a, b, model)
        expected = suggest(a, b, model)
        if fast(a, b, model) != expected or selective(a, b, model) != expected:
            raise ValueError("Нарушена эквивалентность на синтетике")
        for i, n in enumerate(counts):
            verified[i] += n
    return {
        "seed": seed,
        "python": platform.python_version(),
        "weights": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        "repeats": repeats,
        "timings": timing,
        "checked_pairs": samples,
        "matching_key_vectors": verified[0],
        "matching_value_vectors": verified[1],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    report = run()
    with args.out.open("x", encoding="utf8") as f:
        print(json.dumps(report, ensure_ascii=False, indent=2), file=f)
