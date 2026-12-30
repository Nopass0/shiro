"""Verify a duplicate-safe momentum schedule without changing the model or held course tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench.motion_course import (
    FAULTS,
    RATES,
    compile_course,
    group,
    invoke,
    rows,
    sha,
    summarize,
    write,
)
from bench.motion_course_report import (
    EXTRA,
    LOCK,
    SAMPLE_SEED,
    WEIGHTS,
    by_seed,
    verify_lock,
)

CODE = EXTRA + [Path("bench/CoursePace.java"), Path("bench/CourseAdapt.java")]
DEV = Path("reports/motion-pace-dev.json")
ART = Path("reports/motion-pace-freeze.json")
METHODS = ("gates", "steer", "pulse", "pace")
STARTS = {"ordinary": (58147, 48), "perspective": (92341, 48)}
TARGETS = {"20": 0.85, "10": 0.60, "mixed": 0.60, "drop": 0.60, "5": 1.20}


def seal():
    verify_lock()
    return {
        "scope": "One CPU thread, controlled 20-tick/s closed-loop benchmark. Same Java model, physics, permissions, and terrain distributions. Only rolling history of delivered RGB, time and the previous proposal available to the pace correction.",
        "first_protocol": sha(LOCK),
        "sha256": {
            str(p): sha(p)
            for p in [*CODE, DEV, WEIGHTS, Path("bench/motion_course_pace.py")]
        },
        "new_maps": {k: [start, start + n - 1] for k, (start, n) in STARTS.items()},
        "control": "gates",
        "treatment": "pace",
        "paired": "By map with both starts paired. Percentile intervals from 4096 resamples. Same stream order for both methods. Effects on 20 Hz must be exactly zero per trajectory.",
        "score": "Finish rate at 20, 10 and variable rates. Gates per trial at 5 Hz. At 10 Hz and variable updates require improvement relative to previous weights and a lower paired 95% bootstrap endpoint above zero. At 5 Hz require higher gate coverage. Require no repeated input or late disarm for any fault. Judge the transfer maps separately.",
        "minimum": TARGETS,
        "rates": list(RATES),
        "interruptions": list(FAULTS),
    }


def evaluate(runs, totals):
    normal = group([r for r in runs if r["stream"] == "20"], ["seed", "start"])
    identical = all(
        {k: v for k, v in a.items() if k != "policy"}
        == {k: v for k, v in b.items() if k != "policy"}
        for a, b in normal.values()
    )
    checks = {}
    for rate in RATES:
        metric = "gates_per_trial" if rate == "5" else "finish"
        by = by_seed(runs, rate, metric)
        b, f = by["gates"], by["pace"]
        idx = np.random.default_rng(SAMPLE_SEED).integers(len(b), size=(4096, len(b)))
        a = f - b
        interval = np.percentile(a[idx].mean(axis=1), [2.5, 97.5]).round(6).tolist()
        corrected = (
            identical
            if rate == "20"
            else a.mean() > 0
            if rate == "5"
            else interval[0] > 0
        )
        checks[rate] = {
            "metric": metric,
            "base": round(float(b.mean()), 6),
            "pace": round(float(f.mean()), 6),
            "difference": round(float(a.mean()), 6),
            "ci": interval,
            "pass": bool(f.mean() >= TARGETS[rate] and corrected),
        }
    faults = totals["interruptions"]["pace"]
    stopped = all(
        v["cancelled_by_deadline"]
        == v["input_before"]
        == v["active_at_event"]
        == v["trials"]
        and not v["actions_from_event"]
        for v in faults.values()
    ) and not any(z["equal_actions"] for z in totals["rollouts"]["pace"].values())
    return {
        "outcomes": checks,
        "preserved_at_20": identical,
        "stop_pass": stopped,
        "pass": stopped and all(c["pass"] for c in checks.values()),
    }


def execute(args):
    recipe = seal()
    if recipe != json.loads(ART.read_text()):
        raise ValueError("changed inputs")
    directory = args.out.resolve()
    directory.mkdir(parents=True)
    with TemporaryDirectory(dir=directory) as tmp:
        root = Path(tmp)
        cp = compile_course(root, args.sdk, args.fetch, CODE)
        result = {"locked": sha(ART)}
        for label, (first, count) in STARTS.items():
            target = directory / label
            target.mkdir()
            invoke(
                root,
                cp,
                "CourseAdapt",
                WEIGHTS.resolve(),
                target,
                first,
                count,
                "pair",
                egl=True,
            )
            cases = rows(target, first, count, ["gates", "pace"])
            metrics = summarize(target, cases)
            metrics["result"] = evaluate(cases, metrics)
            write(target / "metrics.json", metrics)
            print(label, metrics["result"], flush=True)
            result[label] = metrics
        if seal() != recipe:
            raise ValueError("changed after test")
        write(directory / "report.json", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["lock", "dev", "test"])
    p.add_argument("--sdk", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    if args.task == "lock":
        write(ART, seal())
    elif args.task == "dev":
        verify_lock()
        out = args.out.resolve()
        out.mkdir(parents=True)
        with TemporaryDirectory(dir=out) as tmp:
            root = Path(tmp)
            cp = compile_course(root, args.sdk, args.fetch, CODE)
            invoke(
                root,
                cp,
                "CourseAdapt",
                WEIGHTS.resolve(),
                out,
                1000,
                10,
                "ablate",
                egl=True,
            )
        write(out / "summary.json", summarize(out, rows(out, 1000, 10, METHODS)))
    else:
        execute(args)


if __name__ == "__main__":
    main()
