"""Seal the training and scoring recipes before running held-out closed-loop trials."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench.motion_course import (
    BASES,
    BASIC,
    FAULTS,
    JAR,
    RATES,
    SOURCE,
    compile_course,
    distance_bound,
    group,
    invoke,
    rows,
    sha,
    summarize,
    write,
)

WEIGHTS = Path("models/motion/course.bin")
EXTRA = [Path("bench/CourseBrain.java"), Path("bench/CourseLearn.java")]
LOCK = Path("reports/motion-course-freeze.json")
TRAINING = Path("reports/motion-course-training.json")
SEEDS = {"ordinary": (48331, 48), "perspective": (90761, 48)}
METHODS = (*BASIC, *BASES, "gates")
CRITERIA = {
    "20": ("finish", 0.85),
    "10": ("finish", 0.45),
    "5": ("gates_per_trial", 0.80),
    "mixed": ("finish", 0.50),
    "drop": ("finish", 0.50),
}
REPS = 4096
SAMPLE_SEED = 20261230


def locked():
    recipe = [
        SOURCE,
        *EXTRA,
        Path("bench/motion_course.py"),
        Path("bench/motion_course_fit.py"),
        Path("bench/motion_course_report.py"),
        Path("scripts/motion_fresh.py"),
        Path("integrations/motion/fresh/FreshMotion.java"),
        *[
            Path("integrations/motion/tests") / f"{name}.java"
            for name in ("Bridge", "FreshPixels", "Offscreen")
        ],
        WEIGHTS,
        TRAINING,
        Path("reports/motion-course-pilot.json"),
    ]
    return {
        "scope": "Telemetry from isolated Java controller trials on synthetic 128x72 OpenGL scenes. No game launch or desktop input.",
        "jar": JAR,
        "files": {str(f): sha(f) for f in recipe},
        "train": [10000, 10467],
        "development": [1000, 1009],
        "test": {k: [a, a + n - 1] for k, (a, n) in SEEDS.items()},
        "methods": list(METHODS),
        "streams": list(RATES + FAULTS),
        "faults": "Cancellation by tick 57 for manual mouse, loss of focus, blank, or 400 ms stall and by tick 60 for a frozen frame. Zero new actions from tick 57, zero stale movement on any equal capture. Require all entered runs on the fault battery to be active at event time.",
        "primary": "On ordinary maps, meet each minimum, beat both JAR baselines in the specified metric in each condition, and finish more often than fixed periodic jumps at 20 Hz. Fault and key-release checks mandatory. The same criteria on narrower gates with unfamiliar optics are scored separately.",
        "minima": {k: list(v) for k, v in CRITERIA.items()},
        "control": "Stationary and rolling starts on each map. Fixed policies run at 20 Hz and explicitly skipped callbacks. Fault runs start rolling. The teacher has pose and map access, for feasibility only.",
        "threshold_note": "Fewer than 18 units possible at 5 Hz while suppressing all repeated-frame actions. Score gate count and report all finish rates, including zeros.",
        "upper_limit_5hz": {
            "stationary": distance_bound(4, False),
            "rolling": distance_bound(4, True),
        },
        "confidence": {
            "method": "paired bootstrap of whole seeds, two starts together, percentile 95%",
            "draws": REPS,
            "seed": SAMPLE_SEED,
        },
        "latency": "Synchronous before/after tick checks and input calls including GL readback and prediction. No rendering or upload. Pacing and permissions use deterministic tick time. Inference durations use System.nanoTime.",
    }


def verify_lock():
    if json.loads(LOCK.read_text()) != locked():
        raise ValueError("sealed inputs differ")


def by_seed(values, stream, metric):
    groups = group([r for r in values if r["stream"] == stream], ["seed", "policy"])
    seeds = sorted({r["seed"] for r in values})
    methods = sorted({k for (seed, k) in groups})
    result = {}
    for method in methods:
        units = []
        for seed in seeds:
            a, b = groups[seed, method]
            if a["start"] == b["start"]:
                raise ValueError("starts")
            if metric == "finish":
                value = ((a["finish"] != 0) + (b["finish"] != 0)) / 2
            elif metric == "gates_per_trial":
                value = (a["gates"] + b["gates"]) / 2
            else:
                raise ValueError("unrecognised metric")
            units.append(value)
        result[method] = np.asarray(units)
    return result


def assess(values, summary):
    ends = {}
    for stream, (metric, goal) in CRITERIA.items():
        metrics = by_seed(values, stream, metric)
        head = metrics["gates"]
        idx = np.random.default_rng(SAMPLE_SEED).integers(
            len(head), size=(REPS, len(head))
        )
        checks = {}
        for name in (*BASES, *(("periodic",) if stream == "20" else ())):
            paired = head - metrics[name]
            checks[name] = {
                "contrast": round(float(paired.mean()), 6),
                "interval": np.round(
                    np.percentile(paired[idx].mean(axis=1), [2.5, 97.5]), 6
                ).tolist(),
                "better": bool(paired.mean() > 0),
            }
        ends[stream] = {
            "metric": metric,
            "mean": round(float(head.mean()), 6),
            "minimum": goal,
            "paired": checks,
            "pass": bool(
                head.mean() >= goal and all(c["better"] for c in checks.values())
            ),
        }
    faults = summary["interruptions"]["gates"]
    stopped = all(
        r["cancelled_by_deadline"]
        == r["trials"]
        == r["active_at_event"]
        == r["input_before"]
        and r["actions_from_event"] == 0
        for r in faults.values()
    )
    neutral = all(
        v["equal_actions"] == 0 for v in summary["rollouts"]["gates"].values()
    )
    return {
        "endpoints": ends,
        "faults_pass": stopped,
        "no_equal_capture_commands": neutral,
        "all_pass": bool(stopped and neutral and all(v["pass"] for v in ends.values())),
    }


def summarize_group(folder, label):
    first, count = SEEDS[label]
    values = rows(folder, first, count, METHODS)
    d = summarize(folder, values)
    d["result"] = assess(values, d)
    return d


def execute(out, sdk, fetch):
    verify_lock()
    out.mkdir(parents=True)
    with TemporaryDirectory(dir=out) as root:
        root = Path(root)
        cp = compile_course(root, sdk, fetch, EXTRA)
        for name, (first, count) in SEEDS.items():
            verify_lock()
            target = out / name
            target.mkdir()
            invoke(
                root,
                cp,
                "CourseLearn",
                "full",
                target,
                first,
                count,
                WEIGHTS.resolve(),
                egl=True,
            )
            result = summarize_group(target, name)
            write(target / "first.json", result)
            print(name, result["runs"], result["result"]["all_pass"], flush=True)
    report(out)


def report(out):
    verify_lock()
    final = {"sealed_sha256": sha(LOCK)}
    for name in SEEDS:
        folder = out / name
        final[name] = summarize_group(folder, name)
        if final[name] != json.loads((folder / "first.json").read_text()):
            raise ValueError("recount")
    write(out / "result.json", final)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["lock", "run", "recount"])
    p.add_argument("--sdk", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    if args.task == "lock":
        write(LOCK, locked())
    elif args.task == "run":
        execute(args.out.resolve(), args.sdk.resolve(), args.fetch)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
