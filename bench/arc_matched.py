"""Paired end-to-end CPU microbenchmark. Old and new modules alternate per input.

The reference folder is an importable checkout of the original released ARC
files, validated against the committed source digests (see docs/arc-flow.md).
All calls use the same weights in models/. There is no disk cache of queries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from importlib import import_module
from pathlib import Path
from time import thread_time_ns

import numpy as np

from bench.arc_flow import PARTS, data, stats
from shira.arc import Solver

REV = "8f7fbc91274248f382dbf410fdecad46d477c3ec"
SOURCES = {
    "arc.py": "90d1147bcd3db6217207f9758a97df31a2b46e633e174f026a778b550e5764d4",
    "arc_rules.py": "0e42207320844b44322b99050f56880e6aa6433e1bcfa4163db927cfb2b2fc4c",
    "arc_programs.py": "9ad65448974a0853f007aa6527b857ec28b45eed4b5eda40987b3caacc923461",
    "arc_flow.py": "052ba897c9a66679d0f364ae6d33f90972cc8551bce5ea5f1aaa8c98e66400e6",
    "arc_route.py": "96f53d6bb6ec9dd5dd7d7ec6e38d657c6256efe99afe17957d763b9bb28b64b1",
}


def reference(dest):
    pkg = dest / "arc_control"
    pkg.mkdir()
    (pkg / "__init__.py").touch()
    for filename, signature in SOURCES.items():
        b = subprocess.check_output(["git", "show", f"{REV}:shira/{filename}"])
        if hashlib.sha256(b).hexdigest() != signature:
            raise ValueError("Reference ARC source")
        (pkg / filename).write_bytes(b)
    if "arc_control" in sys.modules:
        raise ValueError("Run in a dedicated process")
    sys.path.insert(0, str(dest))
    try:
        return import_module("arc_control.arc").Solver("models")
    finally:
        sys.path.pop(0)


def corpus(tasks, solvers, rng):
    rows = []
    locked = []
    sig = hashlib.sha256()
    digest = hashlib.sha256()
    checked = 0
    faster = 0
    for i, t in enumerate(tasks):
        for j, q in enumerate(t["test"]):
            got = {}
            times = [0.0, 0.0]
            for model in [0, 1] if rng.integers(2) else [1, 0]:
                start = thread_time_ns()
                result = solvers[model].solve(t["train"], q["input"], budget_ms=10000)
                times[model] = (thread_time_ns() - start) / 1e6
                if not result["complete"]:
                    raise TimeoutError((i, j, model))
                result.pop("elapsed_ms")
                got[model] = result
            if got[0] != got[1]:
                raise ValueError(f"Different results {i} {j}")
            rows.append(times)
            faster += int(times[1] < times[0])
            checked += result["checked"]
            b = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
            sig.update(b)
            grids = [h["output"] for h in result["hypotheses"]]
            digest.update(json.dumps(grids, separators=(",", ":")).encode())
            locked.append(result["output"])
    y = [q["output"] for t in tasks for q in t["test"]]
    arr = np.array(rows)
    return {
        "n": len(rows),
        "matched_results": len(rows),
        "correct": sum(a == b for a, b in zip(locked, y, strict=True)),
        "empty": locked.count(None),
        "speed_wins": faster,
        "checked": checked,
        "signature": sig.hexdigest(),
        "guesses_digest": digest.hexdigest(),
        "old_ms": stats(arr[:, 0].tolist()),
        "new_ms": stats(arr[:, 1].tolist()),
        "paired_speedup": stats((arr[:, 0] / arr[:, 1]).tolist()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("reports/arc_matched.json"))
    a = p.parse_args()
    rng = np.random.default_rng(6274)
    report = {
        "control": REV,
        "seed": 6274,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "units": "ms thread CPU, single process, order randomized per question; all fields compared except elapsed_ms",
    }
    with tempfile.TemporaryDirectory() as tmp:
        solvers = (reference(Path(tmp)), Solver("models"))
        if not all(s.model and s.route for s in solvers):
            raise ValueError("Missing weights")
        warm = data("train")[:4]
        corpus(warm, solvers, rng)
        for part in PARTS[1:]:
            stats_row = corpus(data(part), solvers, rng)
            expected = json.loads(Path(f"reports/arc_flow_{part}.json").read_text())[
                "neural"
            ]["guesses_digest"]
            if stats_row["guesses_digest"] != expected:
                raise AssertionError("published guesses changed")
            report[part] = stats_row
            print(
                part,
                stats_row["n"],
                stats_row["old_ms"]["p50"],
                stats_row["new_ms"]["p50"],
                stats_row["paired_speedup"]["p50"],
                flush=True,
            )
    a.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
