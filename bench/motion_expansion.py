"""Aggregate frozen policies on the same clips, one vote per sampled episode.

This program consumes numerical training and evaluation records only. No frames,
filenames outside a published manifest, or input events leave the machine.
"""

import argparse
import json
import statistics
from pathlib import Path

from .motion_study import compare, index, sha

METRICS = (
    "frames",
    "movement",
    "w",
    "jump",
    "yaw",
    "double",
    "triple",
    "macro",
    "mae",
    "objective",
    "score",
    "idle_counts",
    "idle",
    "rise_mean",
)


def read(path):
    return json.loads(path.read_bytes())


def subset(row):
    return {k: row[k] for k in METRICS if k in row}


def paired(a, b):
    out = compare(a, b)
    for k, v in out.items():
        v["before"] = subset(a[k])
        v["after"] = subset(b[k])
    return out


def summarize(path):
    original = Path("data/vpt_manifest.json")
    extended = Path("data/vpt_expanded.json")
    reserved = Path("data/vpt_expanded_test.json")
    table = index({"original": original, "expanded": extended, "unseen": reserved})
    sets = {}
    for part in ("train", "dev", "test"):
        group = [r for _, r in table.values() if r["part"] == part]
        sets[part] = {
            "episodes": len(group),
            "frames": sum(r["count"] for r in group),
            "source_bytes": sum(r["bytes"] for r in group),
        }
    train = read(path / "joint/report.json")
    if set(train["train"]) != {
        k for k, (_, r) in table.items() if r["part"] == "train"
    }:
        raise ValueError("incorrect training population")
    if set(train["dev"]) != {k for k, (_, r) in table.items() if r["part"] == "dev"}:
        raise ValueError("incorrect validation population")
    train.pop("train")
    train.pop("dev")
    train["learning_curve"] = [
        {k: d[k] for k in ("epoch", "sec", "loss", "score", "move")}
        | {"triple": d["forward_jump_turn"][0]}
        for d in train.pop("scores")
    ]
    train["seconds"] = round(sum(row["sec"] for row in train["learning_curve"]), 3)
    both = {}
    for part in ("dev", "test"):
        path_b = Path(f"reports/motion_v2_{part}.json")
        previous = read(
            path / ("originaldev.json" if part == "dev" else "oldtest.json")
        )
        current = read(path_b)
        for name, entry in [
            ("models/motion.npz", previous),
            ("models/motion-v2.npz", current),
        ]:
            if (
                entry["weights"] != sha(Path(name))
                or entry["combined"]["frames"] != sets[part]["frames"]
            ):
                raise ValueError("wrong weights or frames")
        both[part] = paired(previous, current)
    rust = read(Path("reports/motion_v2_rust.json"))
    run = rust["validation"]
    if rust["weights"] != current["export"] or current["export"] != sha(
        Path("integrations/motion/resources/shiro/motion.bin")
    ):
        raise ValueError("wrong export")
    timings = {}
    for code in ("rust", "java"):
        runs = run[code + "_replay"][1:]
        timings[code] = {
            "n": len(runs),
            "median_of_p50_ms": statistics.median(t["wall_ms"]["p50"] for t in runs),
            "median_of_p95_ms": statistics.median(t["wall_ms"]["p95"] for t in runs),
            "slowest_ms": max(t["wall_ms"]["max"] for t in runs),
            "at_least_50ms": sum(t["wall_ms"]["ticks_ge_50ms"] for t in runs),
        }
    return {
        "source": sets,
        "fit": train,
        "paired": both,
        "replay": timings,
        "commit_before_heldout": "5cbf880",
        "reports": "motion_v2_*.json",
        "caveats": [
            "Validation split influenced selection.",
            "The original 12 episodes are a regression test. Ten additional episodes were held out.",
            "Descriptive bootstrap over paired episodes. Recordings may be correlated.",
            "Timings from packed RGB frames to motor outputs, excluding capture and the game.",
        ],
    }


def refinements(path):
    trials = {}
    for family, n in [("e", 7), ("cu", 6)]:
        for i in range(n):
            key = family + str(i)
            r = read(path / key / "report.json")
            history = r.pop("history")
            r["train"] = len(r["train"])
            r["dev"] = len(r["dev"])
            r["initial"] = subset(history[0])
            r["chosen"] = subset(history[r["best"]])
            r["objective"] = [x["objective"] for x in history]
            trials[key] = r
    return trials


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--pilots", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = summarize(args.dir)
    if args.pilots:
        report["pilots_on_original_dev_only"] = refinements(args.pilots)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report["source"], report["fit"]["seconds"], report["replay"])
