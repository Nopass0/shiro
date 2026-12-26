"""Exact whole-grid comparisons, exclusively on training-derived or generated data."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from scripts.arc_data import SEED, fingerprint, load
from shira.arc import MODEL, Solver, _rank, _Search, _validated
from shira.train_arc import GENERATORS, synthetic

SYNTHETIC_SEED = 91357


def generated(count=250, seed=SYNTHETIC_SEED):
    rng = np.random.default_rng(seed)
    tasks = {}
    for i in range(count):
        demo, query = synthetic(
            rng, GENERATORS[i % len(GENERATORS)], int(rng.integers(1, 4))
        )
        tasks[f"generated-{i}"] = {"train": demo, "test": [query]}
    return tasks


def _percentiles(values):
    return {
        name: round(float(v), 3)
        for name, v in zip(
            ("p50", "p90", "p95", "max"),
            np.percentile(values, [50, 90, 95, 100]),
            strict=True,
        )
    }


def _metrics(tasks, which):
    answers = [r for task in tasks for r in task]
    rank = lambda row: row[which][0]
    correct = lambda r, k: int(0 < rank(r) <= k)
    measurements = {}
    for k in (1, 2, 3):
        measurements[f"top{k}"] = {
            "tasks": sum(all(correct(q, k) for q in task) for task in tasks),
            "questions": sum(correct(q, k) for q in answers),
        }
    answered = [r for r in answers if r["n"] > 0]
    measurements["first_wrong"] = len(answered) - measurements["top1"]["questions"]
    measurements["confidence_groups"] = []
    for lo, hi in ((0, 0.5), (0.5, 0.75), (0.75, 1)):
        group = [r for r in answered if lo <= r[which][1] < hi]
        measurements["confidence_groups"].append(
            {
                "min": lo,
                "max_exclusive": hi,
                "n": len(group),
                "correct_first": sum(correct(r, 1) for r in group),
            }
        )
    if answered:
        measurements["mean_squared_confidence_error"] = round(
            float(np.mean([(q[which][1] - correct(q, 1)) ** 2 for q in answered])), 5
        )
    return measurements


def _sort(data, query, search, candidates, model):
    ranked = _rank(search, candidates.copy(), model)
    data[query] = (
        [item.output for item in ranked],
        ranked[0].confidence if ranked else 0.0,
    )


def evaluate(tasks, models, *, budget_ms=750, base_only=False, programs=True):
    solver = Solver(models)
    if solver.model is None:
        raise ValueError("Train a ranker first")
    records = []
    for task in tasks.values():
        block = []
        for question in task["test"]:
            start = time.perf_counter()
            xs, ys, test = _validated(task["train"], question["input"])
            search = _Search(xs, ys, test, start + budget_ms / 1000, lambda: False)
            candidates = search.run(base_only=base_only, programs=programs)
            record = {
                "checked": search.checked,
                "complete": search.complete,
                "secondary": search.secondary,
                "programs": search.programs,
                "n": len(candidates),
            }
            _sort(record, "learned", search, candidates, solver.model)
            record["ms"] = (time.perf_counter() - start) * 1000
            _sort(record, "heuristic", search, candidates, None)
            # Access the reference only after both rankings are fixed.
            expected = np.asarray(question["output"], dtype=np.uint8)
            for key in ("heuristic", "learned"):
                outputs, confidence = record[key]
                index = next(
                    (
                        n
                        for n, out in enumerate(outputs, 1)
                        if np.array_equal(out, expected)
                    ),
                    0,
                )
                record[key] = (index, confidence)
            block.append(record)
        records.append(block)
    flat = [row for task in records for row in task]
    extra = [row for row in flat if row["secondary"]]
    covered = [row for row in flat if row["programs"]]
    result = {
        "secondary_pass": {
            "attempted_questions": len(extra),
            "answered_questions": sum(row["n"] > 0 for row in extra),
            "exact_questions_first": sum(row["learned"][0] == 1 for row in extra),
            "exact_tasks_gained": sum(
                any(row["secondary"] for row in task)
                and all(row["learned"][0] == 1 for row in task)
                for task in records
            ),
        },
        "of_which_sparse_programs": {
            "invoked_questions": len(covered),
            "answered_questions": sum(row["n"] > 0 for row in covered),
            "exact_questions_first": sum(row["learned"][0] == 1 for row in covered),
            "exact_tasks_gained": sum(
                any(row["programs"] for row in task)
                and all(row["learned"][0] == 1 for row in task)
                for task in records
            ),
        },
        "unit": "A task is exact only if every question matches in dimensions and in every cell.",
        "tasks": len(tasks),
        "questions": len(flat),
        "task_digest": fingerprint(tasks),
        "ranker_sha256": hashlib.sha256(
            (Path(models) / MODEL).read_bytes()
        ).hexdigest(),
        "budget_ms": budget_ms,
        "timeouts": sum(not r["complete"] for r in flat),
        "abstained": sum(r["n"] == 0 for r in flat),
        "multiple_distinct_answers": sum(r["n"] >= 2 for r in flat),
        "oracle_if_perfect_ranking": {
            "tasks": sum(all(q["learned"][0] > 0 for q in task) for task in records),
            "questions": sum(q["learned"][0] > 0 for q in flat),
        },
        "without_network": _metrics(records, "heuristic"),
        "with_network": _metrics(records, "learned"),
        "first_improved": sum(
            r["learned"][0] == 1 and r["heuristic"][0] != 1 for r in flat
        ),
        "first_regressed": sum(
            r["learned"][0] != 1 and r["heuristic"][0] == 1 for r in flat
        ),
        "search_and_neural_ranking_ms": _percentiles([r["ms"] for r in flat]),
        "rules_checked": _percentiles([r["checked"] for r in flat]),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("runs/arc"))
    parser.add_argument(
        "--subset", choices=("train", "dev", "synthetic"), default="dev"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--budget-ms", type=int, default=750)
    parser.add_argument(
        "--base-only", action="store_true", help="Use the original first pass only"
    )
    parser.add_argument(
        "--two-pass",
        action="store_true",
        help="Run the two-pass grammar without sparse action induction",
    )
    args = parser.parse_args()
    if args.base_only and args.two_pass:
        parser.error("Select only one grammar")
    if not 1 <= args.budget_ms <= 10000:
        parser.error("Expected 1 to 10000 ms")
    artificial = args.subset == "synthetic"
    tasks = generated() if artificial else load(args.subset)
    result = {
        "source": "Procedurally generated" if artificial else "ARC-AGI-1 data/training",
        "subset": args.subset,
        "seed": SYNTHETIC_SEED if artificial else SEED,
        "official_evaluation": False,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "system": platform.system(),
        "grammar": "base"
        if args.base_only
        else "extended"
        if args.two_pass
        else "verified",
        **evaluate(
            tasks,
            args.models,
            budget_ms=args.budget_ms,
            base_only=args.base_only,
            programs=not args.two_pass,
        ),
    }
    prefix = "arc-base" if args.base_only else "arc-two" if args.two_pass else "arc"
    path = args.out or Path("reports") / f"{prefix}-{args.subset}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf8")
    print(text, end="")


if __name__ == "__main__":
    main()
