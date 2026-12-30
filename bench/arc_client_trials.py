"""Measure the actual single-thread Solver API and sign decisions, not timings."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from bench.arc_flow import PARTS, data, stats
from shira.arc import Solver


def probe(tasks, solver, budget=10000):
    sign = hashlib.sha256()
    orders = hashlib.sha256()
    wall = []
    cpu = []
    checked = []
    complete = []
    kinds = {}
    locked = []
    for row in tasks:
        block = []
        for q in row["test"]:
            start = time.thread_time_ns()
            result = solver.solve(row["train"], q["input"], budget_ms=budget)
            cpu.append((time.thread_time_ns() - start) / 1e6)
            wall.append(result.pop("elapsed_ms"))
            complete.append(result["complete"])
            checked.append(result["checked"])
            result["confidence"] = round(result["confidence"], 5)
            for h in result["hypotheses"]:
                h["confidence"] = round(h["confidence"], 5)
            item = json.dumps(result, sort_keys=True, separators=(",", ":"))
            sign.update(item.encode("utf-8"))
            guesses = [h["output"] for h in result["hypotheses"]]
            orders.update(json.dumps(guesses, separators=(",", ":")).encode("ascii"))
            family = result.get("fourth")
            if family is not None:
                kinds[str(family)] = kinds.get(str(family), 0) + 1
            block.append(result["output"])
        locked.append(block)
    ranks = []
    for task, group in zip(tasks, locked, strict=True):
        ranks.append(
            [
                (-1 if z is None else int(z == q["output"]))
                for q, z in zip(task["test"], group, strict=True)
            ]
        )
    scores = [v for block in ranks for v in block]
    return {
        "solved": sum(all(r == 1 for r in seq) for seq in ranks),
        "correct": scores.count(1),
        "wrong": scores.count(0),
        "empty": scores.count(-1),
        "tasks": len(tasks),
        "inputs": len(wall),
        "timeouts": len(wall) - sum(complete),
        "predictions": orders.hexdigest(),
        "response": sign.hexdigest(),
        "checked": sum(checked),
        "fourth": kinds,
        "wall_ms": stats(wall),
        "cpu_ms": stats(cpu),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--budget", type=int, default=10000)
    p.add_argument("--part", action="append", choices=PARTS)
    p.add_argument("--repeat", type=int, default=1)
    a = p.parse_args()
    s = Solver("models")
    if not s.model or not s.route:
        raise ValueError("Missing released networks")
    reports = {
        "budget_ms": a.budget,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "runs": [],
    }
    for _ in range(a.repeat):
        batch = {}
        for k in a.part or PARTS[1:]:
            batch[k] = t = probe(data(k), s, a.budget)
            print(k, t["solved"], t["wrong"], t["timeouts"], t["cpu_ms"], flush=True)
        reports["runs"].append(batch)
    a.dest.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
