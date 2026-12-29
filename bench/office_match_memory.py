"""Проверка оптимизированного подбора по сравнению с алгоритмом версии 0426c04."""

import argparse
import gc
import hashlib
import json
import platform
import random
import statistics
import time
from pathlib import Path

from bench import office_overlap_reference as baseline
from bench.office_overlap import memory, naive, table
from bench.office_overlap_pipeline import inputs
from integrations.office import matching as current


def verify(left, right, model):
    a, b = current.profile(left), current.profile(right)
    counts = []
    keys = None
    for goal in ("keys", "amounts"):
        args = left, right, a, b, keys
        expected = list(baseline.candidates(*args))
        actual = list(current.candidates(*args))
        if actual != expected:
            raise ValueError("Расходятся признаки " + goal)
        counts.append(len(actual))
        keys = current.choose(expected, model[goal])
        if keys is None:
            break
    old = baseline.suggest(left, right, model)
    new = current.suggest(left, right, model)
    if old != new:
        raise ValueError("Не совпали решения")
    return sum(counts), new


def peak(seed, shapes):
    reports = []
    for shape in shapes:
        pair = table(random.Random(seed), 4094, 40, shape)
        if current.overlaps(*pair) != naive(*pair):
            raise ValueError("Пересечения неэквивалентны")
        reports.append(
            {
                "shape": shape,
                "rows": 4094,
                "columns": 40,
                "peak_bytes": memory(current.overlaps, pair),
                "reference_peak_bytes": memory(naive, pair),
            }
        )
    return reports


def timings(seed, model, repeats):
    rng = random.Random(seed)
    results = []
    for n, m in [(20, 4), (500, 12), (2300, 40)]:
        for shape in ("random", "copies", "none", "dates"):
            pair = inputs(n, m, shape, rng.randint(0, 2**32 - 1))
            left, right = [f for f, _ in pair]
            vectors, choice = verify(left, right, model)
            raw = {"baseline": [], "current": []}
            methods = [("baseline", baseline), ("current", current)]
            for _ in range(repeats):
                for name, method in methods:
                    gc.collect()
                    start = time.process_time_ns()
                    answer = method.suggest(left, right, model)
                    ms = (time.process_time_ns() - start) / 1e6
                    if answer != choice:
                        raise ValueError("Неустойчивый выбор")
                    raw[name].append(round(ms, 3))
                methods.reverse()
            times = {k: round(statistics.median(v), 3) for k, v in raw.items()}
            results.append(
                {
                    "rows": n,
                    "columns": m,
                    "shape": shape,
                    "bytes": [length for _, length in pair],
                    "vectors": vectors,
                    "choice": choice,
                    "cpu_ms": raw,
                    "median_cpu_ms": times,
                    "factor": round(times["baseline"] / times["current"], 3),
                }
            )
            print(n, m, shape, times, flush=True)
    return results


def run(seed=993024):
    model = current.read_weights()
    result = {
        "seed": seed,
        "reference": "0426c04",
        "python": platform.python_version(),
        "weights": hashlib.sha256(current.WEIGHTS.read_bytes()).hexdigest(),
        "index_entries": current.INDEX_LIMIT,
        "timings": timings(seed, model, repeats=6),
        "memory": peak(seed, ("disjoint", "mixed", "copies", "unique")),
    }
    from bench.train_office_pair import HOLDOUT, sample

    pairs = decisions = vectors = 0
    for _, (left, right, _, _) in sample(seed + 3, 1600, HOLDOUT):
        count, answer = verify(left, right, model)
        pairs += 1
        decisions += int(answer is not None)
        vectors += count
    return dict(
        result,
        checked_pairs=pairs,
        vectors=vectors,
        choices=decisions,
        abstentions=pairs - decisions,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = run()
    with args.out.open("x", encoding="utf-8") as out:
        print(json.dumps(data, indent=2, ensure_ascii=False), file=out)
