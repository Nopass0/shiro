"""Проверить точное пересечение колонок с упаковкой целых счётчиков."""

import argparse
import gc
import json
import platform
import random
import statistics
import time
import tracemalloc
from pathlib import Path


def naive(a, b):
    """Эталон текущего способа подсчёта без повторного пересечения."""
    return [[len(x.keys() & y.keys()) for y in b] for x in a]


def sets(a, b):
    """Промежуточный вариант. Преобразовать словари в множества один раз."""
    right = [set(y) for y in b]
    return [[len(x & y) for y in right] for x in (set(col) for col in a)]


def packed(a, b):
    """Результат [i][j] равен числу общих уникальных ключей i и j."""
    step = max(1, max(map(len, a), default=0).bit_length())
    mask = (1 << step) - 1
    code = {}
    for j, values in enumerate(b):
        mark = 1 << (step * j)
        # Все новые ключи этого столбца ссылаются на одно число.
        for key in values:
            if key in code:
                code[key] += mark
            else:
                code[key] = mark
    result = []
    for source in a:
        vector = sum(filter(None, map(code.get, source)))
        result.append([(vector >> (step * j)) & mask for j in range(len(b))])
    return result


def adaptive(a, b):
    if not a or not b:
        return [[] for _ in a]
    if min(len(a), len(b)) < 6 or min(max(map(len, a)), max(map(len, b))) < 96:
        return naive(a, b)
    if sum(map(len, a)) < sum(map(len, b)):
        return [list(row) for row in zip(*packed(b, a), strict=True)]
    return packed(a, b)


def table(rng, rows, columns, shape):
    """По одной записи в словаре на каждое уникальное значение, как в профиле."""
    pair = []
    for side in range(2):
        order = list(range(rows))
        rng.shuffle(order)
        entries = []
        for j in range(columns):
            data = {}
            for row, i in enumerate(order):
                if shape == "unique":
                    value = f"{rng.randrange(100_000):05d}"
                elif shape == "copies":
                    value = f"Ф-{i:04d}"
                elif shape == "mixed":
                    prefix = j % 7 if j % 5 else 10 + side
                    value = f"{prefix}-{i + side * j:04d}"
                elif shape == "blank":
                    value = "Сообщение"
                elif shape == "disjoint":
                    value = f"{side}/{j:02d}/{i:04d}"
                else:
                    raise ValueError(shape)
                data[value] = row if value not in data else -1
            entries.append({k: v for k, v in data.items() if v >= 0})
        pair.append(entries)
    return pair


def measure(fn, pair, loops):
    start = time.process_time_ns()
    for _ in range(loops):
        actual = fn(*pair)
    elapsed = (time.process_time_ns() - start) / (1_000_000 * loops)
    return actual, elapsed


def memory(fn, pair):
    gc.collect()
    tracemalloc.start()
    try:
        fn(*pair)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def compare(pair, loops, repeats, rng, peak):
    expected = naive(*pair)
    order = [naive, sets, packed, adaptive]
    stats = {method.__name__: [] for method in order}
    for _ in range(repeats):
        rng.shuffle(order)
        for candidate in order:
            actual, t = measure(candidate, pair, loops)
            if actual != expected:
                raise ValueError("Изменился ответ " + candidate.__name__)
            stats[candidate.__name__].append(t)
    summary = {
        method: round(statistics.median(values), 5) for method, values in stats.items()
    }
    result = {
        "median_cpu_ms": summary,
        "runs": repeats,
        "calls_per_run": loops,
        "factor": round(summary["naive"] / summary["adaptive"], 3),
        "cells": sum(map(len, expected)),
        "counted": sum(sum(row) for row in expected),
    }
    if peak:
        result["peak_python_bytes"] = {f.__name__: memory(f, pair) for f in order}
    return result


def benchmark(seed=195517, repeats=5):
    rng = random.Random(seed)
    blocks = []
    for rows, cols, loops in [(16, 4, 100), (512, 8, 10), (2300, 40, 1)]:
        for kind in ("unique", "mixed", "disjoint", "copies", "blank"):
            pair = table(rng, rows, cols, kind)
            result = compare(pair, loops, repeats, rng, rows == 2300)
            blocks.append({"rows": rows, "columns": cols, "shape": kind, **result})
            print(
                rows, cols, kind, result["median_cpu_ms"], result["factor"], flush=True
            )
    return {"seed": seed, "python": platform.python_version(), "cases": blocks}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    record = benchmark()
    with args.out.open("x", encoding="utf8") as f:
        print(json.dumps(record, ensure_ascii=False, indent=2), file=f)
