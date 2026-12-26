"""One frozen evaluation on an independent published ConceptARC corpus.

No task name or group is passed to inference. The benchmark uses one new search
per input. The first and second pass may be measured from the same search,
because later stages are invoked only when the earlier stages abstain.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import tarfile
import time
from pathlib import Path, PurePosixPath

import numpy as np

from bench.arc import _percentiles
from scripts.arc_data import load
from shira import arc

REVISION = "0e67da6af879e4bad3d7cd3c196e8d551b445725"
DIGEST = "f3208d8491528921349ba166cd954d923b9c73ba011412de48c4f03875166980"
PREFIX = f"ConceptARC-{REVISION}/corpus/"
ARCHIVE = Path("data/raw/arc/conceptarc.tar.gz")


def dataset(path):
    with Path(path).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != DIGEST:
            raise ValueError("Expected the pinned ConceptARC archive")
    tasks = []
    with tarfile.open(path, "r:gz") as archive:
        for entry in archive:
            if (
                not entry.isfile()
                or not entry.name.startswith(PREFIX)
                or not entry.name.lower().endswith(".json")
            ):
                continue
            parts = PurePosixPath(entry.name[len(PREFIX) :]).parts
            if not parts or any(p.startswith(".") for p in parts):
                continue
            if not 1 <= entry.size <= 128 * 1024:
                raise ValueError("Unexpected JSON size")
            with archive.extractfile(entry) as f:
                value = json.load(f)
            if not 1 <= len(value["train"]) <= 20 or not 1 <= len(value["test"]) <= 20:
                raise ValueError("Invalid number of examples or queries")
            tasks.append(value)
    if len(tasks) != 160 or sum(len(t["test"]) for t in tasks) != 480:
        raise ValueError(
            f"Observed {len(tasks)} tasks and {sum(len(t['test']) for t in tasks)} questions"
        )
    return tasks


def _key(task):
    """Exact task identity up to pair order. Hidden query labels are omitted."""
    dumps = lambda row: json.dumps(row, separators=(",", ":"), sort_keys=True)
    demos = sorted(dumps(pair) for pair in task["train"])
    inputs = sorted(dumps(question["input"]) for question in task["test"])
    return hashlib.sha256(dumps([demos, inputs]).encode("ascii")).digest()


def solve(tasks, ranker, budget_ms=750):
    locked = []
    for task in tasks:
        block = []
        for question in task["test"]:
            start = time.perf_counter()
            x, y, q = arc._validated(task["train"], question["input"])
            search = arc._Search(x, y, q, start + budget_ms / 1000, lambda: False)
            ranked = arc._rank(search, search.run(), ranker)
            block.append(
                {
                    "pass": 2 if search.programs else int(search.secondary),
                    "complete": search.complete,
                    "guesses": tuple(h.output for h in ranked[:3]),
                    "ms": (time.perf_counter() - start) * 1000,
                }
            )
        locked.append(block)
    return locked


def score(tasks, locked):
    # Every prediction in the entire corpus is complete before we inspect
    # the first labeled query. Count all questions, including abstentions.
    blocks = []
    for task, block in zip(tasks, locked, strict=True):
        group = []
        for question, row in zip(task["test"], block, strict=True):
            reference = arc._grid(question["output"])
            guesses = row["guesses"]
            rank = next(
                (i for i, x in enumerate(guesses, 1) if np.array_equal(x, reference)), 0
            )
            group.append((row["pass"], rank, bool(guesses)))
        blocks.append(group)
    stats = {}
    for n, key in enumerate(("base", "two_pass", "verified")):
        variants = [
            [
                (rank if answered else -1) if phase <= n else -1
                for phase, rank, answered in group
            ]
            for group in blocks
        ]
        ranks = [rank for group in variants for rank in group]
        results = {
            "abstained": ranks.count(-1),
            "incorrect_questions_first": len(ranks) - ranks.count(-1) - ranks.count(1),
            "tasks_with_any_question_correct_first": sum(
                1 in group for group in variants
            ),
        }
        for k in (1, 2, 3):
            results[f"top{k}"] = {
                "tasks": sum(
                    all(0 < rank <= k for rank in group) for group in variants
                ),
                "questions": sum(0 < rank <= k for rank in ranks),
            }
        stats[key] = results
    return stats


def evaluate(tasks, models):
    learner = arc.Solver(models)
    if learner.model is None:
        raise ValueError("Train the ARC ranker first")
    prior = {
        _key(task) for subset in ("train", "dev") for task in load(subset).values()
    }
    distinct = {_key(task) for task in tasks}
    predictions = solve(tasks, learner.model)
    flat = [row for block in predictions for row in block]
    base = Path(__file__).resolve().parents[1]
    sources = [
        base / "shira" / name for name in ("arc.py", "arc_rules.py", "arc_programs.py")
    ]
    digests = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [*sources, Path(models) / arc.MODEL]
    }
    return {
        "source": "ConceptARC by Moskvichev, Odouard and Mitchell (2023), MIT License. https://github.com/victorvikram/ConceptARC",
        "commit": REVISION,
        "sha256": DIGEST,
        "solver_sha256": digests,
        "official_arc_evaluation": False,
        "used_for_tuning": False,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "system": platform.system(),
        "tasks": len(tasks),
        "questions": len(flat),
        "distinct_unlabeled_tasks": len(distinct),
        "exact_unlabeled_overlap_with_arc1_training400": len(distinct & prior),
        "overlap_test": "Exact demonstrated pairs plus new inputs, ignoring order and any test labels. No claim of semantic independence.",
        "unit": "A task requires every test grid exact, including shape. At top-k the valid rank may differ by question.",
        "budget_ms": 750,
        "timeouts": sum(not row["complete"] for row in flat),
        "full_search_ms": _percentiles([row["ms"] for row in flat]),
        **score(tasks, predictions),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, default=Path("reports/arc-concept.json"))
    args = p.parse_args()
    report = evaluate(dataset(args.archive), args.models)
    content = json.dumps(report, indent=2) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(content, "utf8")
    print(content, end="")


if __name__ == "__main__":
    main()
