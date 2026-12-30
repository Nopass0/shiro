"""Freeze paired low-frequency closed-loop controls, including simple baselines."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np

from bench.motion_course import sha

WEIGHTS = Path("models/motion/coast.bin")
TRAIN = Path("reports/motion-coast-training.json")
REPORT = Path("reports/motion-coast-")
DEV = Path(str(REPORT) + "dev.json")
FREEZE = Path(str(REPORT) + "freeze.json")
TEST = Path(str(REPORT) + "held.json")
TRIALS = {"dev": (941_281, 80), "held": (3_571_771, 96)}
MODES = ("original", "straight", "joint", "coast")
STREAMS = ("5", "20", "10", "mixed", "fault", "cut", "esc")
SOURCE = Path("bench/prism/coast.rs")
DRAWS = 20000
SEED = 689803
FILES = (
    [
        Path("bench/prism/" + f)
        for f in ("coast_report.py", "rehearsal.rs", "steer.py", "coast.rs")
    ]
    + [
        Path("integrations/prism/src/" + f + ".rs")
        for f in ("body", "trial", "render", "control", "steer", "coast")
    ]
    + [Path("integrations/course/src/" + f + ".rs") for f in ("brain", "world")]
    + [
        Path("models/motion/" + f + ".bin")
        for f in ("course", "stride", "prism", "coast")
    ]
    + [TRAIN, Path("shira/optim.py")]
)


def cases(part):
    seed, n = TRIALS[part]
    # Fixed ordering across arms in case of transient machine contention.
    # Only trajectories have acceptance thresholds, not wall-clock times.
    for rate in STREAMS:
        for idx in range(n):
            for start in (0, 1):
                order = MODES if rate == "5" else ("original", "coast")
                shift = (idx + start) % len(order)
                for m in order[shift:] + order[:shift]:
                    yield (seed + idx, start, rate, m)


def settings():
    train = json.loads(TRAIN.read_bytes())
    if train["model"] != sha(WEIGHTS):
        raise ValueError("wrong coast.bin")
    return {
        "sources": {str(p): sha(p) for p in FILES},
        "splits": {k: list(v) for k, v in TRIALS.items()},
        "held_rows": len(list(cases("held"))),
        "bootstrap": {"seed": SEED, "maps": DRAWS},
        "approval": "All flags in compare. No reruns or tuning on the first held pass.",
    }


def load_rows(raw, part):
    rows = {}
    for r in csv.DictReader(io.StringIO(raw.decode("ascii"))):
        i = (int(r["seed"]), int(r["start"]), r["rate"], r["method"])
        if i in rows:
            raise ValueError("duplicate case")
        obj = {
            k: int(v)
            for k, v in r.items()
            if k
            not in {
                "seed",
                "start",
                "rate",
                "method",
                "distance",
                "angle",
                "us",
                "peak",
                "trajectory",
            }
        }
        for k in ("distance", "angle", "us", "peak"):
            obj[k] = float(r[k])
            if not np.isfinite(obj[k]):
                raise ValueError("nonfinite")
        obj["trajectory"] = r["trajectory"]
        if (
            not 1 <= obj["ticks"] <= 160
            or obj["late"]
            or obj["finish"] > 0
            and obj["gates"] != 3
        ):
            raise ValueError("invalid trajectory")
        rows[i] = obj
    if set(rows) != set(cases(part)) or len(rows) != len(list(cases(part))):
        raise ValueError("incomplete set")
    return rows


def table(rows):
    out = {}
    for stream in STREAMS:
        modes = {}
        for name in MODES:
            values = [v for k, v in rows.items() if k[2:] == (stream, name)]
            if not values:
                continue
            total = {
                k: sum(v[k] for v in values)
                for k in (
                    "ticks",
                    "gates",
                    "hits",
                    "blocked",
                    "leaps",
                    "together",
                    "proposed",
                    "skipped",
                    "side",
                    "stale",
                    "late",
                )
            }
            for k in ("distance", "angle"):
                total[k] = round(sum(v[k] for v in values) / len(values), 6)
            total["n"] = len(values)
            total["finish"] = sum(v["finish"] > 0 for v in values)
            total["mean_step_us"] = round(
                sum(v["us"] for v in values) / total["ticks"], 3
            )
            total["max_step_us"] = max(v["peak"] for v in values)
            total["stopped"] = sum(v["stop"] > 0 for v in values)
            modes[name] = total
        out[stream] = modes
    return out


def paired(rows, method):
    which = sorted(k for k in rows if k[2:] == ("5", "coast"))
    pair = [(rows[k], rows[k[:-1] + (method,)]) for k in which]
    delta = np.array(
        [
            [
                int(a["finish"] > 0) - int(b["finish"] > 0),
                a["hits"] - b["hits"],
                a["blocked"] - b["blocked"],
                a["distance"] - b["distance"],
            ]
            for a, b in pair
        ]
    )
    mat = delta.reshape(-1, 2, 4).mean(1)
    rnd = np.random.default_rng(SEED)
    index = rnd.integers(0, len(mat), (DRAWS, len(mat)))
    avg = mat[index].mean(1)
    move = {
        key: {
            "delta": round(float(v), 7),
            "interval": np.quantile(avg[:, j], [0.025, 0.975]).round(7).tolist(),
        }
        for j, (key, v) in enumerate(
            zip(("finish", "hits", "blocked", "distance"), mat.mean(0), strict=True)
        )
    }
    move["wins"] = sum(int(n > 0) for n in delta[:, 0])
    move["losses"] = sum(int(n < 0) for n in delta[:, 0])
    return move


def compare(rows, summary):
    paired_results = {m: paired(rows, m) for m in MODES if m != "coast"}
    base = paired_results["original"]
    alt = paired_results["straight"]
    primary = summary["5"]
    ok = {
        "finish_gain_at_least_8pp": base["finish"]["delta"] >= 0.08,
        "positive_lower_limit": base["finish"]["interval"][0] > 0,
        "distance_no_regression": base["distance"]["delta"] >= 0,
        "no_more_contacts": base["hits"]["delta"] <= 0,
        "at_least_10pct_fewer_than_straight": primary["coast"]["hits"]
        <= primary["straight"]["hits"] * 0.9,
        "at_most_4pp_lost_vs_straight": alt["finish"]["delta"] >= -0.04,
        "no_loss_of_joint_actions": primary["coast"]["together"]
        >= primary["original"]["together"],
        "other_schedules_exact": all(
            r["trajectory"] == rows[k[:-1] + ("original",)]["trajectory"]
            for k, r in rows.items()
            if k[2] in {"20", "10", "mixed", "fault"}
        ),
        "all_stops": all(
            not r["late"] and r["stop"] == {"cut": 49, "esc": 49, "fault": 60}[k[2]]
            for k, r in rows.items()
            if k[2] in {"cut", "esc", "fault"}
        ),
    }
    return {"paired": paired_results, "checks": ok, "approved": all(ok.values())}


def compile_at(root):
    exe = root / "coast"
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "--cfg",
            "prism_bench",
            "-Copt-level=3",
            "-Ctarget-cpu=x86-64",
            str(SOURCE),
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


def run(root, part):
    root.mkdir(exist_ok=True, parents=True)
    target = DEV if part == "dev" else TEST
    lock = settings()
    if (
        target.exists()
        or (part == "dev" and FREEZE.exists())
        or (part == "held" and lock != json.loads(FREEZE.read_bytes()))
    ):
        raise ValueError("use the frozen source in a fresh checkout")
    exe = compile_at(root)
    route = "".join(" ".join(map(str, key)) + "\n" for key in cases(part)).encode(
        "ascii"
    )
    data = subprocess.check_output([str(exe)], input=route)
    with (root / (part + ".csv")).open("xb") as f:
        f.write(data)
    rows = load_rows(data, part)
    summary = table(rows)
    report = {
        "part": part,
        "attempts": len(rows),
        "input_sha256": hashlib.sha256(route).hexdigest(),
        "csv_sha256": hashlib.sha256(data).hexdigest(),
        "summary": summary,
        **compare(rows, summary),
    }
    with target.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    if part == "dev":
        with FREEZE.open("x", encoding="utf8") as f:
            json.dump(lock, f, indent=2)
            f.write("\n")
    print(report["checks"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("part", choices=tuple(TRIALS))
    cli.add_argument("scratch", type=Path)
    args = cli.parse_args()
    run(args.scratch, args.part)
