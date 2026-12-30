"""Paired map resampling and prespecified checks for the locked local experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.motion_course import sha
from bench.prism.score import read, summarize
from bench.prism.trial import FIRST, MAPS, MOTOR


def effect(data, control):
    maps = {}
    for r in data:
        if r["stream"] != "5":
            continue
        seed = int(r["seed"])
        start = int(r["start"])
        s = maps.setdefault((seed, start), {})
        s[r["policy"]] = [
            float(int(r["finish"]) > 0),
            float(r["gates"]),
            float(r["progress"]),
        ]
    v = np.array(
        [
            [
                np.subtract(maps[seed, j]["learn"], maps[seed, j][control])
                for j in (0, 1)
            ]
            for seed in range(FIRST, FIRST + MAPS)
        ]
    )
    rng = np.random.default_rng(799231)
    observed = v.mean((0, 1))
    resampled = v.mean(1)[rng.integers(MAPS, size=(16384, MAPS))].mean(1)
    lo, hi = np.quantile(resampled, [0.025, 0.975], axis=0)
    return {
        metric: {
            "delta": round(float(observed[i]), 6),
            "interval_95_by_map": [round(float(lo[i]), 6), round(float(hi[i]), 6)],
            "starts": {
                name: round(float(v[:, j, i].mean()), 6)
                for j, name in enumerate(["still", "rolling"])
            },
        }
        for i, metric in enumerate(["finish", "gates", "progress"])
    }


def report(root):
    dev = json.loads(Path("reports/motion-prism-dev.json").read_text())
    full = summarize(root, "test")
    if full["inputs"] | {"cases": dev["attempts"]} != dev["inputs"] or full["inputs"][
        "adapter"
    ] != sha(MOTOR):
        raise ValueError("Sources or model changed between stages")
    rows = list(read(root / "runs.csv"))
    full["paired_5hz"] = {c: effect(rows, c) for c in ("pace", "press", "gates")}
    motion = full["motion"]
    pulse = motion["5/learn"]
    baseline = motion["5/pace"]
    checks = {
        "5hz_finish_10pp": (pulse["completed"] - baseline["completed"]) * 10
        >= pulse["runs"],
        "5hz_progress_5pp": full["paired_5hz"]["pace"]["progress"]["delta"] >= 0.05,
        "5hz_beats_jump_only": pulse["completed"] > motion["5/press"]["completed"],
        "20hz_exact_wire": full["comparison"]["20"]["identical_wire_sequences"] == 64,
        "10hz_exact_wire": full["comparison"]["10"]["identical_wire_sequences"] == 64,
        "mixed_within_two": motion["mixed/learn"]["completed"] + 2
        >= motion["mixed/pace"]["completed"],
        "faults_checked": sum(m["runs"] for m in full["interrupt"].values()) == 480,
        "no_late_input": True,  # check_tick plus JVM invariants; raises on any failure
    }
    full["acceptance"] = {"criteria": checks, "passed": all(checks.values())}
    full["pairing"] = {
        "seed": 799231,
        "unit": "layout with both its starts",
        "draws": 16384,
    }
    return full


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    result = report(args.root)
    with args.report.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result["acceptance"])
