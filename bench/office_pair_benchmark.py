"""Отдельная оценка зафиксированных весов, правил и подсказки без сети."""

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path
from statistics import median

from bench.train_office_pair import DEV, HOLDOUT, TRAIN, baseline, sample
from integrations.office.matching import (
    WEIGHTS,
    candidates,
    profile,
    read_weights,
    suggest,
)


def choose(options):
    ordered = sorted(options, reverse=True)
    if not ordered or (len(ordered) > 1 and ordered[0][0] - ordered[1][0] < 0.08):
        return None
    return ordered[0][1]


def overlap_only(a, b):
    """Сравнить сам факт совпадения значений с обученными признаками."""
    left, right = profile(a), profile(b)
    keys = choose((v[-10], key) for key, v in candidates(a, b, left, right))
    if not keys:
        return None
    values = choose(
        (v[-4], key) for key, v in candidates(a, b, left, right, keys) if v[-4] >= 0.4
    )
    return [list(x) for x in zip(keys, values, strict=True)] if values else None


def classify(solution, wanted):
    if solution == wanted:
        return "right" if wanted else "declined"
    if solution is None:
        return "missed"
    return "wrong" if wanted else "unsafe"


def benchmark(n, seed, train_info):
    model = read_weights()
    signature = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    if signature != train_info["sha256"]:
        raise ValueError("Контрольная сумма отличается от версии обучения")
    known = {term for group in [*TRAIN, *DEV] for term in group}
    if known.intersection({term for group in HOLDOUT for term in group}):
        raise ValueError("Словари пересекаются")
    summary = {key: Counter() for key in ("headers", "overlap", "learned")}
    groups = {}
    timing = []
    swapped = 0
    for name, (left, right, keys, amounts) in sample(seed, n, HOLDOUT):
        wanted = (
            [list(x) for x in zip(keys, amounts, strict=True)]
            if keys and amounts
            else None
        )
        simple = baseline(left, right)
        exact = overlap_only(left, right)
        t = time.perf_counter_ns()
        guess = suggest(left, right, model)
        timing.append((time.perf_counter_ns() - t) / 1e6)
        back = suggest(right, left, model)
        swapped += guess != (None if back is None else back[::-1])
        for method, result in [
            ("headers", simple),
            ("overlap", exact),
            ("learned", guess),
        ]:
            label = classify(result, wanted)
            summary[method][label] += 1
            groups.setdefault(name, {}).setdefault(method, Counter())[label] += 1
    return {
        "seed": seed,
        "tables": n,
        "sha256": signature,
        "bytes": WEIGHTS.stat().st_size,
        "median_ms": round(median(timing), 3),
        "p95_ms": round(sorted(timing)[math.ceil(len(timing) * 0.95) - 1], 3),
        "swapped_inconsistent": swapped,
        "totals": summary,
        "profiles": groups,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--items", type=int, default=1600)
    cli.add_argument("--seed", type=int, default=7458121)
    args = cli.parse_args()
    stats = benchmark(args.items, args.seed, json.loads(args.train.read_bytes()))
    print(stats["totals"])
    with args.out.open("x", encoding="utf8") as out:
        print(json.dumps(stats, ensure_ascii=False, indent=2), file=out)
