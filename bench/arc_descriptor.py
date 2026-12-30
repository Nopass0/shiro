"""Check exact binary32 equivalence and feature-only timings on frozen tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import thread_time_ns

import numpy as np

from bench.arc_flow import PARTS, data, stats
from shira import arc, arc_bits, arc_route


def grids():
    rng = np.random.default_rng(2708)
    for h in range(1, 31):
        for w in range(1, 31):
            for n in (1, 2, 10):
                a = rng.integers(n, size=(h, w), dtype=np.uint8)
                b = rng.integers(n, size=(h, w), dtype=np.uint8)
                yield [(a, b), (b[::-1], a[:, ::-1])]


def compare(pairs):
    ref = arc_route.describe(pairs)
    out = arc_bits.describe(pairs)
    if ref.tobytes() != out.tobytes():
        raise AssertionError(np.flatnonzero(ref != out))
    return ref


def verify(items):
    sig = hashlib.sha256()
    total = 0
    for pairs in items:
        sig.update(compare(pairs).tobytes())
        total += 1
    return {"sets": total, "sha": sig.hexdigest()}


def cases(subset):
    for task in data(subset):
        demo = [(arc._grid(p["input"]), arc._grid(p["output"])) for p in task["train"]]
        if all(x.shape == y.shape for x, y in demo):
            yield demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--result", type=Path, default=Path("reports/arc_descriptor.json"))
    a = p.parse_args()
    table = {"features": arc_route.FEATURES, "fuzz": verify(grids())}
    print(table, flush=True)
    for subset in PARTS:
        tasks = list(cases(subset))
        row = verify(tasks)
        t = {"numpy": [], "bits": []}
        for i in range(3):
            for j, items in enumerate(tasks):
                for key in list(t)[:: (1 if (i + j) % 2 else -1)]:
                    fn = arc_route.describe if key == "numpy" else arc_bits.describe
                    start = thread_time_ns()
                    fn(items)
                    t[key].append((thread_time_ns() - start) / 1e3)
        row["cpu_us"] = {k: stats(v) for k, v in t.items()}
        table[subset] = row
        print(
            subset, row["sets"], *(v["p50"] for v in row["cpu_us"].values()), flush=True
        )
    a.result.write_text(json.dumps(table, indent=2) + "\n")


if __name__ == "__main__":
    main()
