"""Verify the two-lane standalone simulator against archived, independent trajectories."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import tempfile
from collections import Counter
from itertools import zip_longest
from pathlib import Path

REFERENCE = Path("reports/motion-prism-held.json")
RATES = ("20", "10", "mixed", "5", "frozen")
MODES = ("pace", "learn", "press")
EXACT = [
    "tick",
    "scheduled",
    "active",
    "keys",
    "ground",
    "collision",
    "gates",
    "leaps",
    "mixed_leaps",
    "blocked",
]
FLOATS = ["x", "y", "z", "pitch", "yaw", "dp", "dy"]
KEYS = ["seed", "start", "stream", "policy"]
TOL = 1e-5


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def retained(source):
    for row in csv.DictReader(source):
        if row["stream"] in RATES and row["policy"] in MODES:
            yield row


def compare(traces, rust):
    digest = 14695981039346656037
    errors = Counter()
    max_abs = dict.fromkeys(FLOATS, 0.0)
    summary = {}
    first = None
    tasks = ticks = 0
    for expected, actual in zip_longest(retained(traces), csv.DictReader(rust)):
        if (
            expected is None
            or actual is None
            or any(expected[k] != actual[k] for k in KEYS)
        ):
            raise ValueError(f"Trajectory order or length mismatch at row {ticks + 1}")
        group = expected["stream"] + "/" + expected["policy"]
        info = summary.setdefault(group, {"attempts": 0, "steps": 0, "issues": 0})
        tasks += int(expected["tick"] == "1")
        ticks += 1
        info["attempts"] += int(expected["tick"] == "1")
        info["steps"] += 1
        # Rust test checks these same fields without needing any trace files.
        state = [
            int(expected["seed"]) - 1536931,
            int(expected["start"]),
            RATES.index(expected["stream"]),
            MODES.index(expected["policy"]),
        ]
        for v in bytes(state + [int(expected[k]) for k in EXACT]):
            digest = ((digest ^ v) * 1099511628211) & ((1 << 64) - 1)
        mismatch = [k for k in EXACT if int(expected[k]) != int(actual[k])]
        for k in FLOATS:
            delta = abs(float(expected[k]) - float(actual[k]))
            if not math.isfinite(delta):
                raise ValueError("Nonfinite coordinate")
            max_abs[k] = max(max_abs[k], delta)
            if delta > TOL:
                mismatch.append(k)
        if mismatch:
            errors.update(mismatch)
            info["issues"] += 1
            if first is None:
                first = dict(zip(KEYS, (expected[k] for k in KEYS)))
                first.update(tick=int(expected["tick"]), fields=mismatch)
    if (tasks, ticks) != (640, 79852):
        raise ValueError(f"Missing reference data: {tasks}, {ticks}")
    return {
        "attempts": tasks,
        "steps": ticks,
        "exact_fields": EXACT,
        "discrete_fnv1a64": f"{digest:016x}",
        "max_abs_error": max_abs,
        "tolerance": TOL,
        "issues": dict(errors),
        "first_issue": first,
        "by_stream": summary,
    }


def parity(root: Path):
    evidence = json.loads(REFERENCE.read_bytes())["evidence"]
    for name in ("trace.csv", "jobs.txt"):
        if sha(root / name) != evidence[name]:
            raise ValueError(
                f"Reference does not match the sealed JVM/JS experiment: {name}"
            )
    with tempfile.TemporaryDirectory(prefix="prism-native-") as tmp:
        exe = Path(tmp) / "compare.exe"
        native = Path(tmp) / "native.csv"
        subprocess.run(
            [
                "rustc",
                "--edition=2021",
                "-Copt-level=3",
                "-Ctarget-cpu=x86-64",
                "-Ccodegen-units=1",
                "-Cpanic=abort",
                "integrations/prism/compare.rs",
                "-o",
                exe,
            ],
            check=True,
        )
        with (root / "jobs.txt").open("rb") as tasks, native.open("wb") as out:
            subprocess.run([exe], stdin=tasks, stdout=out, check=True)
        with (root / "trace.csv").open() as ref, native.open() as generated:
            metrics = compare(ref, generated)
        return dict(
            scope="Dry full-block corridor. JVM policy + PrismarineJS vs Rust. No packet stack in Rust.",
            compiler=subprocess.check_output(["rustc", "--version"], text=True).strip(),
            reference_sha256=sha(REFERENCE),
            trace_sha256=evidence["trace.csv"],
            native_sha256=sha(native),
            **metrics,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root",
        type=Path,
        help="Directory with the preserved sealed trace.csv and jobs.txt",
    )
    p.add_argument("report", type=Path)
    a = p.parse_args()
    report = parity(a.root)
    with a.report.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    if report["issues"]:
        raise SystemExit(f"Native replay diverged: {report['first_issue']}")
    print(report["attempts"], report["steps"], report["discrete_fnv1a64"])
