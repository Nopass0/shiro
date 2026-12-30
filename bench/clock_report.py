"""Collect locked optimizer comparisons and query-disjoint command scores."""

import argparse
import hashlib
import json
import statistics
from itertools import product
from pathlib import Path

from bench.clock_hold import build, direct, overlap, real_goal
from bench.command_sets import FILES, cases, token_key
from shira.planner import Planner
from shira.router import Router
from shira.semantic import Meaning

BASE = (313, 379)
SEEDS = BASE + (224, 561, 781, 996)
PAIRS = {"adam": BASE, "a": BASE, "n": BASE, "sd": SEEDS, "s": SEEDS}


def mean(x):
    return round(statistics.mean(x), 7)


def compare(left, right, key):
    values = [round(x[key] - y[key], 7) for x, y in zip(left, right, strict=True)]
    obs = abs(sum(values))
    null = [
        sum(a * b for a, b in zip(values, signs, strict=True))
        for signs in product([-1, 1], repeat=len(values))
    ]
    return {
        "left_minus_right": values,
        "average": mean(values),
        "wins": sum(d > 0 for d in values),
        "exact_two_sided_sign_flip": round(
            sum(abs(s) >= obs - 1e-10 for s in null) / len(null), 6
        ),
    }


def study(runs, host, variant, seed, data):
    name = f"{variant}-{seed}"
    root = runs / name
    rep = json.loads((root / "planner.json").read_text())
    weight = root / "planner.npz"
    sha = hashlib.sha256(weight.read_bytes()).hexdigest()
    assert sha == rep["sha256"] and rep["seed"] == seed and rep["steps"] == 5200
    assert (
        rep["train"] == 105000 and rep["auxiliary_weight"] == 0 and rep["lr"] == 0.0035
    )
    assert rep["opt"] == ("adamw" if variant in ("adam", "sd") else "clock")
    assert rep.get("query_scale", 1.0) == (0.03 if variant.startswith("s") else 1.0)
    if rep["opt"] == "clock":
        assert (
            rep["packing"] == "int8" and rep["align"] == 0 and rep["response"] == 0.12
        )
        assert rep.get("native", False) == (variant != "a")
    best = max(rep["history"], key=lambda row: row["goal_and_plan"] + 0.2 * row["goal"])
    assert rep["best_step"] == best["step"]
    host.model = Planner(weight)
    rows, inputs = data
    idle = real_goal(host, rows)
    task = direct(host.model, inputs)
    print(
        name, rep["test"]["goal_and_plan"], idle["correct"], task["joint"], flush=True
    )
    return {
        "seed": seed,
        "sha256": sha,
        "optimizer_bytes": rep["opt_bytes"],
        "seconds_shared_host": rep["history"][-1]["seconds"],
        "selected_step": best["step"],
        "selection_joint": best["goal_and_plan"],
        "test_joint": rep["test"]["goal_and_plan"],
        "test_goal": rep["test"]["goal"],
        "test_exact": rep["test"]["exact"],
        "test_continue": rep["test"]["followup"],
        "test_no_events_joint": rep["test_no_history"]["goal_and_plan"],
        "test_no_state_or_events_joint": rep["test_no_state_or_history"][
            "goal_and_plan"
        ],
        **{f"idle_{k}": v for k, v in idle["correct"].items()},
        "context_joint": task["joint"],
        "context_exact": task["plans"],
        "context_all_six": task["complete_queries"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs/relay"))
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--base", type=Path, default=Path(".local/models"))
    ap.add_argument("--out", type=Path, default=Path("reports/row_clock.json"))
    a = ap.parse_args()
    sets = cases()
    rows = sets["hold"]
    keys = {token_key(q) for _, q in rows}
    history = overlap(keys)
    data = rows, build(rows)
    host = Router(a.models, Meaning(a.base), request=False)
    report = {
        "query_sha256": {k: FILES[k][1] for k in ("hold", "sound")},
        "hold_queries": len(rows),
        "contexts": len(rows) * 6,
        "overlap": history,
        "scope": "PLAY replaced by sound requests for the whole comparison. Idle includes NEXT with empty state (guarded). Repeated contexts are not independent. Timings are under concurrent load.",
        "variants": {
            "adam": "AdamW scale 1",
            "a": "RowClock torch int8 scale 1",
            "n": "RowClock rust int8 scale 1",
            "sd": "AdamW scale 0.03",
            "s": "RowClock rust int8 scale 0.03",
        },
    }
    runs = report["runs"] = {
        version: [study(a.runs, host, version, s, data) for s in seeds]
        for version, seeds in PAIRS.items()
    }
    report["shipped_reproduced"] = (
        runs["adam"][0]["sha256"]
        == hashlib.sha256((a.models / "planner.npz").read_bytes()).hexdigest()
    )
    fields = (
        "test_joint",
        "test_goal",
        "test_exact",
        "idle_direct",
        "idle_vote",
        "idle_with_rules",
        "context_joint",
        "context_all_six",
    )
    report["means"] = {
        v: {k: mean(row[k] for row in result) for k in fields}
        for v, result in runs.items()
    }
    report["paired_s_vs_sd"] = {k: compare(runs["s"], runs["sd"], k) for k in fields}
    print(report["paired_s_vs_sd"]["test_joint"])
    a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
