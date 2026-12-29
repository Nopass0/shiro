"""Paired closed-loop measurements of the delayed actuator experiment."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from .slalom_report import evaluate, parity, training


def scores(root):
    with root.with_suffix(".episodes.csv").open() as f:
        all_rows = list(csv.DictReader(f))
    result = defaultdict(dict)
    for row in all_rows:
        key = int(row["seed"])
        goal = int(row["goal"])
        if row["hard"] != "1" or goal not in {0, 1} or goal in result[key]:
            raise ValueError("bad paired course")
        result[key][goal] = (row["scale"], int(row["status"] == "Complete"))
    if not result or any(len(v) != 2 for v in result.values()):
        raise ValueError("both colours required")
    return result


def match(left, right):
    """The course is the independent unit. Keep both colours in one cluster."""
    a = scores(left)
    b = scores(right)
    if a.keys() != b.keys():
        raise ValueError("different seeds")
    diff = []
    for key, x in a.items():
        y = b[key]
        if any(x[g][0] != y[g][0] for g in (0, 1)):
            raise ValueError("different sensitivities")
        diff.append(sum(y[g][1] - x[g][1] for g in (0, 1)))
    wins = sum(v > 0 for v in diff)
    losses = sum(v < 0 for v in diff)
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    return {
        "units": len(diff),
        "improved_courses": wins,
        "lost_courses": losses,
        "ties": len(diff) - n,
        "delta_completions": sum(diff),
        "sign_test_two_sided": p,
    }


def report(folder):
    out = folder / "latency"
    results = {}
    for label, delay in [("now", 0), ("one", 50), ("final", 100)]:
        a = out / ("base-" + label)
        b = out / ("trained-" + label)
        result = {"base": evaluate(a), "trained": evaluate(b), "paired": match(a, b)}
        if (
            result["paired"]["delta_completions"]
            != result["trained"]["complete"] - result["base"]["complete"]
        ):
            raise ValueError("score mismatch")
        results[str(delay)] = result
    return {
        "platform": "Linux x86-64. EPYC 9V74 shared, single simulation thread. Time includes contention.",
        "hz": 20,
        "unit": "One seed with two colour goals. Same seeds repeated at other delays.",
        "fit": {k: training(folder / k) for k in ["queued", "queued2"]},
        "pilot_100ms": {
            k: evaluate(out / k)
            for k in ["no", "corr", "learn", "f0", "f1", "f2", "teacher", "q0", "q1"]
        },
        "independent_by_delay_ms": results,
        "export_100ms": parity(folder / "queued2", delay=2),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    print(json.dumps(report(a.root), indent=2, allow_nan=False))
