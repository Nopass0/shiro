"""Closed-loop comparison of JAR controllers with distinct sensor and permission faults."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.motion_fresh import compile_at, fabric, invoke

JAR = "e50a3322f4b535987f3bb0d57a48d7acecf0aaa2b035bcf83e165fa705af7261"
SOURCE = Path("bench/MotionCourse.java")
BASIC = ("still", "run", "periodic", "teacher")
BASES = ("timing", "fresh")
RATES = ("20", "10", "5", "mixed", "drop")
FAULTS = ("frozen", "mouse", "focus", "blank", "clock")
EVENT = 57
TICKS = 160


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def distance_bound(period, rolling):
    """Optimistic 1D upper bound in units 1e-4, without collisions or task constraints.

    Maximise distance over *all* jump schedules including ones rejected by the
    input guard. Since speed is nonnegative, ceiling every multiply/divide only
    increases the attainable distance. Landing occurs after 11 airborne updates.
    """
    states = {(0, 1800 if rolling else 0): 0}
    if period < 1:
        raise ValueError("period")
    for t in range(1, TICKS):
        fresh = (t - 1) % period == 0
        following = {}
        for (air, v), d in states.items():
            drag = 76 if air else 41
            # Ceil 0.285*1.07*10000, the maximum possible forward drive.
            u = (v * drag + (100 - drag) * 3050 * fresh + 99) // 100
            for j in [0, 11] if fresh and not air else [max(air - 1, 0)]:
                s = (j, u)
                following[s] = max(following.get(s, 0), d + u)
        states = following
    return max(states.values()) / 10000


def compile_course(root, sdk, fetch, extra=()):
    jar, cp = compile_at(root, sdk, fetch, True, SOURCE)
    if sha(jar) != JAR:
        raise ValueError("unexpected Fresh JAR")
    if extra:
        fabric.compile_sources(list(extra), root / "classes", cp)
    return cp


def run_base(output, first, count, sdk, fetch):
    output.mkdir(parents=True)
    with TemporaryDirectory(dir=output) as scratch:
        root = Path(scratch)
        cp = compile_course(root, sdk, fetch)
        invoke(root, cp, "MotionCourse", output.resolve(), first, count, egl=True)


def plan(first, count, methods):
    for seed in range(first, first + count):
        for policy in methods:
            for start in (0, 1):
                for stream in ("20", "drop") if policy in BASIC else RATES:
                    yield (seed, start, stream, policy)
            if policy not in BASIC:
                for fault in FAULTS:
                    yield (seed, 1, fault, policy)


def check(row):
    if not (
        1 <= row["ticks"] <= TICKS
        and 0 <= row["gates"] <= 3
        and 0 <= row["progress"] <= 1
    ):
        raise ValueError("physics bounds")
    if not (
        0
        <= row["turning_leaps"]
        <= row["leaps"]
        <= row["jump"]
        <= row["actions"]
        <= row["ticks"]
    ):
        raise ValueError("jump counts")
    if (
        row["actions"] != row["before"] + row["after"]
        or row["equal_actions"] > row["equal"]
    ):
        raise ValueError("command accounting")
    fault = row["stream"] in FAULTS
    if bool(row["finish"]) != (row["gates"] == 3 and row["progress"] == 1):
        raise ValueError("false finish")
    stop = row["stop"]
    if stop and row["disarmed"] != row["ticks"] - stop + 1:
        raise ValueError("unexpected rearm")
    if not fault and not (stop or row["finish"]):
        raise ValueError("trial incomplete")
    if fault and row["ticks"] != EVENT + 19:
        raise ValueError("insufficient observation after interruption")
    if fault and row["stream"] != "frozen" and (row["after"] or not 0 < stop <= EVENT):
        raise ValueError("movement after permission loss")
    if row["policy"] not in BASIC and row["policy"] != "timing":
        if row["equal_actions"]:
            raise ValueError("movement on duplicate image")
        if row["stream"] == "frozen" and (row["after"] or not 0 < stop <= EVENT + 3):
            raise ValueError("failure to halt on frozen input")


def rows(directory, first, count, methods):
    expected = set(plan(first, count, methods))
    all_rows = []
    with (directory / "runs.csv").open(encoding="ascii") as f:
        for items in csv.DictReader(f):
            row = {
                k: v
                if k in ("policy", "stream")
                else (float(v) if k == "progress" else int(v))
                for k, v in items.items()
            }
            ident = tuple(row[k] for k in ("seed", "start", "stream", "policy"))
            if ident not in expected:
                raise ValueError("duplicate or unplanned trial")
            expected.remove(ident)
            check(row)
            all_rows.append(row)
    if expected:
        raise ValueError("missing trials")
    return all_rows


def group(records, keys):
    parts = defaultdict(list)
    for row in records:
        parts[tuple(row[k] for k in keys)].append(row)
    return dict(parts)


def durations(directory, records, method, rate):
    data = np.fromfile(
        directory / f"{method}-{rate}.bin", dtype=[("kind", "u1"), ("ns", ">i8")]
    )
    wanted = sum(min(r["ticks"], r["stop"] or TICKS, TICKS - 1) for r in records)
    if len(data) != wanted or any(data["kind"] > 2) or any(data["ns"] < 0):
        raise ValueError("incomplete timing trace")
    out = {}
    for label, ix in [("all", None), ("new", 0), ("equal", 1), ("dropped", 2)]:
        us = data["ns"] if ix is None else data["ns"][data["kind"] == ix]
        if len(us):
            out[label] = {
                "n": len(us),
                "us_p50_p95_p99_max": np.round(
                    np.percentile(us / 1000, [50, 95, 99, 100]), 3
                ).tolist(),
                "over_50ms": int((us > 50_000_000).sum()),
            }
    return out


def stats(records):
    wins = [r["finish"] for r in records if r["finish"]]
    return {
        "trials": len(records),
        "finishes": len(wins),
        "finish_median_ticks": float(np.median(wins)) if wins else None,
        "progress": round(sum(r["progress"] for r in records) / len(records), 6),
        "early_stop": sum(0 < r["stop"] < TICKS for r in records),
        **{
            k: sum(r[k] for r in records)
            for k in (
                "gates",
                "contacts",
                "blocked",
                "leaps",
                "turning_leaps",
                "triples",
                "actions",
                "forward",
                "jump",
                "equal",
                "equal_actions",
                "dropped",
            )
        },
    }


def summarize(directory, values):
    normal = {}
    faults = {}
    for (policy, rate), items in sorted(group(values, ["policy", "stream"]).items()):
        if rate in FAULTS:
            deadline = EVENT + (3 if rate == "frozen" else 0)
            faults.setdefault(policy, {})[rate] = {
                "trials": len(items),
                "active_at_event": sum(
                    r["stop"] == 0 or r["stop"] >= EVENT for r in items
                ),
                "input_before": sum(r["before"] > 0 for r in items),
                "actions_from_event": sum(r["after"] for r in items),
                "cancelled_by_deadline": sum(0 < r["stop"] <= deadline for r in items),
                "action_from_200ms": sum(r["post_frozen"] for r in items),
            }
        else:
            totals = stats(items)
            totals["stationary_start"] = stats([r for r in items if not r["start"]])
            totals["rolling_start"] = stats([r for r in items if r["start"]])
            if policy not in BASIC:
                totals["latency"] = durations(directory, items, policy, rate)
            normal.setdefault(policy, {})[rate] = totals
    return {
        "runs": len(values),
        "rollouts": normal,
        "interruptions": faults,
        "csv_sha256": sha(directory / "runs.csv"),
    }
