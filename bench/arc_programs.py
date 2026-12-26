"""Compare fixed variants on internal folds of the original 320 fitting tasks.

The earlier grammar has used all 320 tasks. This internal split is a development
diagnostic, not a claim about performance on never-observed tasks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench.arc import _percentiles
from scripts.arc_data import fingerprint, load
from shira import arc
from shira.arc_programs import learn

SPLIT_SEED = 314159
ORDER = ("original", "fit", "verify")


def split(tasks, seed=SPLIT_SEED):
    keys = sorted(
        tasks,
        key=lambda key: hashlib.sha256(
            f"shiro-arc-compose:{seed}:{key}".encode("ascii")
        ).digest(),
    )
    n = len(keys) * 3 // 4
    return (
        {key: tasks[key] for key in keys[:n]},
        {key: tasks[key] for key in keys[n:]},
    )


def benchmark(tasks, ranker, ms=750):
    records = []
    for task in tasks.values():
        block = []
        for question in task["test"]:
            start = time.perf_counter()
            x, y, q = arc._validated(task["train"], question["input"])
            search = arc._Search(x, y, q, start + ms / 1000, lambda: False)
            candidates = arc._rank(search, search.run(programs=False), ranker)
            duration = time.perf_counter() - start
            outputs = [v.output for v in candidates[:3]]
            results = dict.fromkeys(ORDER, outputs)
            elapsed = {}
            timeouts = [not search.complete]
            if not outputs and search.complete:
                for mode in ("fit", "verify"):
                    tic = time.process_time_ns()
                    sub = arc._Search(
                        x,
                        y,
                        q,
                        time.perf_counter() + ms / 1000 - duration,
                        lambda: False,
                    )
                    try:
                        learn(sub, verify=mode == "verify")
                    except arc._Stop:
                        sub.complete = False
                    extra = arc._rank(sub, list(sub.found.values()), ranker)
                    elapsed[mode] = (time.process_time_ns() - tic) / 1e6
                    results[mode] = [v.output for v in extra[:3]]
                    timeouts.append(not sub.complete)
            # No program accesses the reference. Compare the frozen lists last.
            answer = np.asarray(question["output"], np.uint8)
            row = {"timed_out": any(timeouts), "elapsed": elapsed}
            for mode, proposals in results.items():
                row[mode] = next(
                    (
                        j
                        for j, z in enumerate(proposals, 1)
                        if np.array_equal(answer, z)
                    ),
                    -1 if proposals else 0,
                )
            block.append(row)
        records.append(block)
    rows = [row for block in records for row in block]
    result = {
        "tasks": len(tasks),
        "questions": len(rows),
        "task_digest": fingerprint(tasks),
        "timeouts_any": sum(r["timed_out"] for r in rows),
        "tested_questions": sum(bool(r["elapsed"]) for r in rows),
    }
    for method in ORDER:
        values = [r["elapsed"][method] for r in rows if method in r["elapsed"]]
        result[method] = {
            "exact_tasks": sum(
                all(row[method] == 1 for row in task) for task in records
            ),
            "exact_tasks_top3": sum(
                all(row[method] > 0 for row in task) for task in records
            ),
            "incorrect_questions_first": sum(row[method] not in (0, 1) for row in rows),
            "new_questions_answered": sum(
                bool(r[method]) and not r["original"] for r in rows
            ),
            "new_questions_exact": sum(
                r[method] == 1 and not r["original"] for r in rows
            ),
            "extra_cpu_ms_per_abstention": _percentiles(values) if values else {},
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, default=Path("reports/arc-selection.json"))
    args = p.parse_args()
    solver = arc.Solver(args.models)
    if solver.model is None:
        raise ValueError("Train the ARC ranker first")
    fit, check = split(load("train"))
    info = {
        "source": "ARC-AGI-1 training only, seeded 240/80 within a previously used 320.",
        "split_seed": SPLIT_SEED,
        "official_evaluation": False,
        "ranker_sha256": hashlib.sha256(
            (args.models / arc.MODEL).read_bytes()
        ).hexdigest(),
        "budget_ms": 750,
        "fit240": benchmark(fit, solver.model),
        "check80": benchmark(check, solver.model),
    }
    content = json.dumps(info, indent=2) + "\n"
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(content, "utf8")
    print(content, end="")


if __name__ == "__main__":
    main()
