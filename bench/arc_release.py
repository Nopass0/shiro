"""Ensure complete searches release their arrays without waiting for cyclic GC."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
import weakref
from pathlib import Path

from bench.arc_flow import PARTS, data, stats
from shira import arc
from shira.arc_route import Route


def evaluate(rows, ranker, route):
    gs = hashlib.sha256()
    kept = 0
    total = 0
    retained_queries = 0
    cpu = []
    wall = []
    for t in rows:
        for row in t["test"]:
            start = time.perf_counter()
            t0 = time.thread_time_ns()
            s = arc._Search(
                *arc._validated(t["train"], row["input"]), start + 10, lambda: False
            )
            guesses = arc._rank(s, s.run(flow=True, route=route), ranker)
            if not s.complete:
                raise TimeoutError("incomplete search")
            cpu.append((time.thread_time_ns() - t0) * 1e-6)
            wall.append((time.perf_counter() - start) * 1000)
            gs.update(
                json.dumps(
                    [h.output.tolist() for h in guesses[:3]], separators=(",", ":")
                ).encode()
            )
            ref = weakref.ref(s)
            q = weakref.ref(s.query.a)
            del s, guesses
            total += 1
            kept += int(ref() is not None)
            retained_queries += int(q() is not None)
    return {
        "inputs": total,
        "retained": kept,
        "retained_queries": retained_queries,
        "cpu_ms": stats(cpu),
        "elapsed_ms": stats(wall),
        "predictions": gs.hexdigest(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("reports/arc_release.json"))
    a = p.parse_args()
    reports = {}
    ranker = arc._load_ranker("models")
    route = Route.read("models")
    for k in PARTS[1:]:
        rows = data(k)
        gc.collect()
        enabled = gc.isenabled()
        gc.disable()
        try:
            reports[k] = row = evaluate(rows, ranker, route)
        finally:
            if enabled:
                gc.enable()
            gc.collect()
        expected = json.loads(Path("reports/arc_matched.json").read_text())[k][
            "guesses_digest"
        ]
        if row["predictions"] != expected:
            raise ValueError("Predictions changed")
        print(k, row, flush=True)
    a.output.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
