"""Exercise complete file sessions or benchmark the decision-only traces."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from collections import Counter
from pathlib import Path

from shira.deskwork import Deskwork, scenarios
from shira.deskwork.folder import _directory

from . import choose, trajectory


def _distribution(times):
    ordered = sorted(times)
    return {
        "median": round(statistics.median(times), 3),
        "p95": round(ordered[(len(times) * 95 - 1) // 100], 3),
        "max": round(max(times), 3),
    }


def run_session(d, trace=None):
    """Use observable text only. Compare the available menus to accelerated traces."""
    state = d.observe()
    actions = Counter()
    while state["status"] == "active":
        if state["steps"] > 96:
            raise AssertionError("Лимит числа шагов в демонстрации.")
        ident = choose(state)
        if trace is not None:
            predicted, target = next(trace)
            same = (
                state["task"] == predicted["task"]
                and predicted["candidates"] == state["candidates"]
                and all(
                    state["facts"].get(k) == predicted["facts"].get(k)
                    for k in ("selected", "document", "letter")
                )
            )
            if not same or ident != target:
                raise AssertionError("Различие между текстовым и файловым режимом.")
        state = d.step(ident, revision=state["revision"])
        if not state["ok"]:
            raise AssertionError((ident, state["message"]))
        actions[state["app"]] += 1
    if trace is not None and next(trace, None) is not None:
        raise AssertionError("Трасса не завершена.")
    if state["status"] != "done" or not state["facts"]["review"]["ok"]:
        raise AssertionError("Не пройдена проверка файлов.")
    return state, actions


def measure(
    root, *, rows=240, seed=21031, wordings=(0, 1, 2, 3), repeat=1, trace_count=1200
):
    root = _directory(root)
    names = scenarios()
    report = {
        "rows_per_session": rows,
        "first_seed": seed,
        "wordings": list(wordings),
        "profiles": len(names),
        "cpu_timing": "process_time, one thread, includes choice and validation",
    }
    count = 0
    actions = 0
    timings = []
    floor = 1000
    ceil = 0
    by_app = Counter()
    if trace_count:
        for i in range(trace_count):
            t = time.process_time_ns()
            # The scoring-only paraphrase is excluded from this training-speed run.
            seq = list(trajectory(i % len(names), seed + i, rows, wording=i % 3))
            timings.append((time.process_time_ns() - t) / 1e6)
            actions += len(seq)
        report["traces"] = {
            "sessions": trace_count,
            "actions": actions,
            "cpu_ms": _distribution(timings),
        }
    seconds = []
    ready = []
    steps = []
    bytes_written = []
    tests = 0
    observations = 0
    for iteration in range(repeat):
        for w in wordings:
            for i, profile in enumerate(names):
                # Independent seed sets for the four phrasings.
                number = seed + trace_count + ((iteration * 4 + w) * len(names) + i)
                kw = {
                    "scenario": profile["id"],
                    "seed": number,
                    "rows": rows,
                    "wording": w,
                }
                reference = list(trajectory(**kw))
                for view, _ in reference:
                    floor = min(floor, len(view["candidates"]))
                    ceil = max(ceil, len(view["candidates"]))
                with tempfile.TemporaryDirectory(
                    dir=root, prefix="desk-check-"
                ) as work:
                    start = time.process_time_ns()
                    desk = Deskwork.create(work, **kw)
                    ready.append((time.process_time_ns() - start) / 1e6)
                    state, apps = run_session(desk, iter(reference))
                    seconds.append((time.process_time_ns() - start) / 1e6)
                    by_app.update(apps)
                    count += 1
                    steps.append(state["steps"])
                    tests += len(state["facts"]["review"]["checks"])
                    observations += len(reference)
                    bytes_written.append(sum(item["size"] for item in state["files"]))
    if count:
        report["disk"] = {
            "sessions": count,
            "passed": count,
            "checks": tests,
            "matching_menus_and_decisions": observations,
            "candidate_range": [floor, ceil],
            "steps": sum(steps),
            "by_application": dict(sorted(by_app.items())),
            "creation_cpu_ms": _distribution(ready),
            "end_to_end_cpu_ms": _distribution(seconds),
            "artifact_bytes": _distribution(bytes_written),
        }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="existing local directory")
    p.add_argument(
        "--example",
        choices=[s["id"] for s in scenarios()],
        help="leave one completed example under --root",
    )
    p.add_argument("--rows", type=int, default=240)
    p.add_argument("--seed", type=int, default=21031)
    p.add_argument("--wording", type=int, choices=range(4))
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--traces", type=int, default=1200)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report and (args.report.exists() or args.report.is_symlink()):
        p.error("choose a new report file")
    if (
        args.repeat < 0
        or args.traces < 0
        or not args.example
        and not (args.repeat or args.traces)
    ):
        p.error("no work requested")
    if args.example:
        desk = Deskwork.create(
            args.root, args.example, args.seed, args.rows, wording=args.wording or 0
        )
        state, _ = run_session(desk)
        report = {
            "example": args.example,
            "steps": state["steps"],
            "checks": len(state["facts"]["review"]["checks"]),
            "ok": state["facts"]["review"]["ok"],
        }
        print(desk.path)
    else:
        what = (0, 1, 2, 3) if args.wording is None else (args.wording,)
        report = measure(
            args.root,
            rows=args.rows,
            seed=args.seed,
            wordings=what,
            repeat=args.repeat,
            trace_count=args.traces,
        )
    data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.report:
        with args.report.open("x", encoding="utf8") as f:
            f.write(data + "\n")
    print(data)


if __name__ == "__main__":
    main()
