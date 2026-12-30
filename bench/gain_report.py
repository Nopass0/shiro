"""Verify a full paired replay before publishing aggregate counts and timings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from collections import Counter, defaultdict
from itertools import groupby, pairwise
from math import isfinite
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "reports/gain-shared-freeze.json"
PARTS = {"dev": (1371909, 10), "test": (1582049, 96)}
FILES = (
    "bench/gain.rs",
    "src/voxel/optical.rs",
    "bench/gain_report.py",
    "src/voxel/scene.rs",
    "src/voxel/render.rs",
    "src/voxel/motion.rs",
    "src/voxel/slalom.rs",
    "src/voxel/slalom/track.rs",
    "src/voxel/slalom/brain.rs",
    "src/voxel/slalom/lag.rs",
    "src/voxel/slalom/cadence.rs",
    "src/voxel/slalom/retina.rs",
    "models/motion-slalom.bin",
    "models/slalom_cadence.bin",
)
FIELDS = [
    "seed",
    "init",
    "delay",
    "relative",
    "adaptive",
    "tick",
    "fresh",
    "gain",
    "score",
    "turn",
    "scale",
    "estimate",
    "shift",
    "render_ns",
    "sensor_ns",
    "pilot_ns",
    "total_ns",
    "raw_yaw",
    "yaw",
    "pitch",
    "mask",
    "goal",
    "done",
    "jumps",
    "bars",
    "faults",
    "gusts",
    "knocks",
    "aim_error",
    "actual_yaw",
    "residual",
    "state",
]
FLOAT = {
    "relative",
    "gain",
    "score",
    "turn",
    "scale",
    "estimate",
    "raw_yaw",
    "yaw",
    "pitch",
    "aim_error",
    "actual_yaw",
    "residual",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def signature():
    files = {}
    for name in FILES:
        data = (ROOT / name).read_bytes()
        if name.endswith((".rs", ".py")):
            data = data.replace(b"\r\n", b"\n")
        files[name] = hashlib.sha256(data).hexdigest()
    return {"sources": files, "test": list(PARTS["test"]), "dev": list(PARTS["dev"])}


def schedule(first, n):
    for i in range(n):
        for init in (0, 1):
            for delay in (2, 0):
                for relative in (0.5, 2.0, 1.0):
                    for second in (0, 1):
                        yield (
                            first + i,
                            init,
                            delay,
                            relative,
                            second ^ ((i + init) % 2),
                        )


def stream(path):
    with path.open("r", encoding="ascii", newline="") as f:
        data = csv.reader(f)
        require(next(data, []) == FIELDS, "header")
        for row in data:
            require(len(row) == len(FIELDS), "record")
            vals = {
                k: float(v) if k in FLOAT else int(v)
                for k, v in zip(FIELDS[:-1], row[:-1], strict=True)
            }
            require(all(isfinite(x) for x in vals.values()), "non-finite record")
            vals["state"] = row[-1]
            yield vals


def keys(r):
    return tuple(r[k] for k in FIELDS[:5])


def validate(rows):
    seed, init, delay, relative, adaptive = keys(rows[0])
    require(len(rows) <= 460 and init in (0, 1) and delay in (0, 2), "bad episode")
    ref = rows[0]["scale"]
    shift = rows[0]["shift"]
    require(0.76 <= ref <= 1.23 and 52 <= shift <= 76, "sensitivity")
    progress = Counter()
    age = movement = 0
    for tick, r in enumerate(rows):
        require(
            r["tick"] == tick and r["goal"] == (init ^ (progress["done"] & 1)), "order"
        )
        require(
            r["shift"] == shift
            and abs(r["scale"] - ref * (relative if tick >= shift else 1)) < 2e-6,
            "changed gain",
        )
        mask = r["mask"]
        require(0 <= mask < 64 and mask & 12 != 12, "incorrect mask")
        require(
            abs(r["yaw"]) <= 14 and abs(r["pitch"]) <= 9 and abs(r["raw_yaw"]) <= 14,
            "turn",
        )
        require(
            tick >= delay or not any((mask, r["yaw"], r["pitch"])),
            "unexpected startup input",
        )
        require(0.43 <= r["estimate"] <= 2.5 and 0 <= r["score"] <= 1, "sensor")
        require(
            abs(r["residual"] - (r["scale"] * r["yaw"] - r["raw_yaw"])) < 0.00005,
            "residual",
        )
        require(r["fresh"] in (0, 1), "frame flag")
        age = 0 if r["fresh"] else age + 1
        require((r["fresh"] or tick) and age < 4, "stale")
        if r["turn"]:
            require(
                adaptive and r["fresh"] and abs(r["turn"] - movement) < 0.00004,
                "future action",
            )
        if r["fresh"]:
            movement = 0
        movement += r["yaw"]
        if not adaptive:
            require(
                r["estimate"] == 1 and r["yaw"] == r["raw_yaw"] and not r["gain"],
                "baseline",
            )
        for key in ("jumps", "done", "bars", "faults", "gusts", "knocks"):
            require(0 <= r[key] - progress[key] <= 1, "invalid counter")
            progress[key] = r[key]
        require(
            0 <= r["bars"] <= r["done"] <= 6 and r["gusts"] <= 6, "invalid progress"
        )
        times = [r[k] for k in ("render_ns", "sensor_ns", "pilot_ns")]
        require(min(times) >= 0 and r["total_ns"] >= sum(times) - 3, "timing")
        require((r["state"] == "Running") == (tick < len(rows) - 1), "incomplete")
        require((r["state"] == "Complete") == (r["done"] == 6), "bad finish")
    require(
        rows[-1]["state"] in ("Complete", "WrongGate", "Edge", "Timeout"), "terminal"
    )
    return seed, init


def stable(rows, start, *, required=3, predicate):
    """First run of consecutive ticks passing the predicate."""
    consecutive = 0
    for i, r in enumerate(rows[start:], start):
        consecutive = (consecutive + 1) if predicate(r) else 0
        if consecutive >= required:
            return i - required + 1 - start
    return None


def episode(rows):
    validate(rows)
    final = rows[-1]
    first = rows[0]
    shift = first["shift"]
    after = rows[shift:]
    clean = final["state"] == "Complete" and not final["faults"]
    counter = Counter()
    jumps = 0
    gusts = []
    for i, r in enumerate(rows):
        move = (r["mask"] & 33) == 33 and abs(r["yaw"]) >= 1.0
        counter["run_turn"] += int(move)
        counter["run_turn_jump_command"] += int(move and r["mask"] & 16 != 0)
        counter["run_turn_takeoff"] += int(move and r["jumps"] > jumps)
        counter["visual"] += r["fresh"]
        counter["after_shift"] += int(i >= shift)
        if i > 0 and i >= shift and r["gusts"] > rows[i - 1]["gusts"]:
            gusts.append(i)
        jumps = r["jumps"]
    # Grade stability against commanded rotation. A gust is an external
    # impulse, not part of actuator sensitivity. Keep both signals separate.
    locked = stable(
        rows, shift, predicate=lambda r: abs(r["estimate"] / r["scale"] - 1) <= 0.15
    )
    values = [abs(r["residual"]) for r in after]
    crossings = []
    for i in gusts:
        gate = rows[i]["done"]
        baseline = rows[i]["faults"]
        # Require the gate to be crossed within 12 ticks after the gust,
        # without contact. Count a terminal state as a censored failure.
        time = next(
            (
                j - i
                for j in range(i + 1, min(i + 13, len(rows)))
                if rows[j]["done"] > gate and rows[j]["faults"] == baseline
            ),
            None,
        )
        if time is not None:
            crossings.append(time)
    return {
        **{
            k: final[k]
            for k in ("state", "done", "jumps", "bars", "faults", "gusts", "knocks")
        },
        **counter,
        "clean": int(clean),
        "ticks": len(rows),
        "locked": locked,
        "gusts_after_shift": len(gusts),
        "passed_in_600ms": crossings,
        "residual_sum": sum(values),
        "after_pulses": len(after),
        "actual_yaw_variation": sum(
            abs(b["actual_yaw"] - a["actual_yaw"]) for a, b in pairwise(after)
        ),
        "turn_reversals": sum(
            a["actual_yaw"] * b["actual_yaw"] < 0
            and min(abs(a["actual_yaw"]), abs(b["actual_yaw"])) >= 3
            for a, b in pairwise(after)
        ),
    }


def percentiles(values, factor=1.0, levels=(50, 95, 99, 100)):
    if not len(values):
        return []
    return np.round(np.percentile(values, levels) * factor, 6).tolist()


def times(values):
    a = np.asarray(values, dtype=np.int64)
    return {
        "ticks": len(a),
        "over_50ms": int(np.count_nonzero(a[:, 3] > 50_000_000)),
        "ms_p50_p95_p99_max": {
            k: percentiles(v, 1e-6)
            for k, v in zip(
                ("render", "sensor", "pilot", "total", "sensor_plus_pilot"),
                [*a.T, a[:, 1] + a[:, 2]],
                strict=True,
            )
        },
    }


def summarize(episodes):
    def total(k):
        return sum(e[k] for e in episodes)

    n = total("ticks")
    post = total("after_pulses")
    crossings = [v * 50 for e in episodes for v in e["passed_in_600ms"]]
    locked = [e["locked"] * 50 for e in episodes if e["locked"] is not None]
    return {
        "trials": len(episodes),
        "finish_without_collision": total("clean"),
        "state": dict(Counter(e["state"] for e in episodes)),
        **{
            k: total(k)
            for k in (
                "done",
                "jumps",
                "bars",
                "faults",
                "gusts",
                "knocks",
                "ticks",
                "visual",
                "run_turn",
                "run_turn_jump_command",
                "run_turn_takeoff",
            )
        },
        "hz": round(20 * total("visual") / n, 4),
        "post_switch": {
            "ticks": post,
            "activated": sum(e["after_pulses"] > 0 for e in episodes),
            "residual_degrees_mae": round(total("residual_sum") / post, 4)
            if post
            else None,
            "turn_variation_per_tick": round(total("actual_yaw_variation") / post, 4)
            if post
            else None,
            "large_reversals_per_1000": round(1000 * total("turn_reversals") / post, 4)
            if post
            else None,
            "gains_within_15pct_three_ticks": len(locked),
            "first_lock_ms_p50_p95_p99_max": percentiles(locked),
            "gusts": total("gusts_after_shift"),
            "gusts_crossed_without_collision_in_600ms": len(crossings),
            "gust_crossing_ms_p50_p95_p99_max": percentiles(crossings),
        },
    }


def paired(episodes):
    """Resample whole tracks, preserving two initial goals and conditions."""
    changes = defaultdict(list)
    outcome = Counter()
    for (seed, init, delay, relative, adaptive), item in episodes.items():
        if adaptive:
            continue
        match = episodes[seed, init, delay, relative, 1]
        delta = match["clean"] - item["clean"]
        changes[seed].append(delta)
        outcome[{-1: "lost", 0: "same", 1: "gained"}[delta]] += 1
    by_track = np.array([sum(v) / len(v) for v in changes.values()])
    rng = np.random.default_rng(15931)
    sample = rng.choice(by_track, size=(10000, len(by_track))).mean(1)
    return {
        "tracks": len(by_track),
        "trials": sum(outcome.values()),
        **dict(outcome),
        "delta_pp": round(float(by_track.mean() * 100), 4),
        "paired_ci95_pp": percentiles(sample, 100.0, (2.5, 97.5)),
    }


def report(path, first, n):
    expected = schedule(first, n)
    episodes = {}
    latency = defaultdict(list)
    initial = {}
    timeline = hashlib.sha256()
    for key, iterator in groupby(stream(path), keys):
        require(next(expected, None) == key, "mismatched schedule")
        rows = list(iterator)
        item = episode(rows)
        episodes[key] = item
        seed, init, delay, _relative, adaptive = key
        pair = (seed, init, delay, adaptive)
        before = tuple(
            tuple(
                r[k]
                for k in ("mask", "yaw", "pitch", "goal", "done", "fresh", "actual_yaw")
            )
            for r in rows[: rows[0]["shift"]]
        )
        if pair in initial:
            require(
                before == initial[pair], "a future change affected earlier decisions"
            )
        else:
            initial[pair] = before
        timeline.update(bytes((int(item["clean"]), int(item["done"]))))
        for r in rows:
            cost = tuple(
                r[k] for k in ("render_ns", "sensor_ns", "pilot_ns", "total_ns")
            )
            latency[adaptive, r["fresh"]].append(cost)
    require(next(expected, None) is None, "truncated run")
    runs = {}
    for delay in (0, 2):
        for gain in (0.5, 1.0, 2.0):
            condition = {k: e for k, e in episodes.items() if k[2:4] == (delay, gain)}
            runs[f"{50 * delay}ms_x{gain}"] = {
                "baseline": summarize([e for k, e in condition.items() if not k[-1]]),
                "adaptive": summarize([e for k, e in condition.items() if k[-1]]),
                "paired": paired(condition),
            }
    return {
        "first": first,
        "tracks": n,
        "trials": len(episodes),
        "ticks": sum(e["ticks"] for e in episodes.values()),
        "outcome_sha256": timeline.hexdigest(),
        "changed": paired({k: e for k, e in episodes.items() if k[3] != 1}),
        "unchanged": paired({k: e for k, e in episodes.items() if k[3] == 1}),
        "conditions": runs,
        "timing": {
            f"{'adaptive' if k else 'baseline'}_{'rgb' if v else 'reuse'}": times(ms)
            for (k, v), ms in latency.items()
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("freeze", "dev", "test"))
    p.add_argument("log", nargs="?", type=Path)
    p.add_argument("output", nargs="?", type=Path)
    p.add_argument("--run", type=Path)
    args = p.parse_args()
    stamp = signature()
    if args.part == "freeze":
        with LOCK.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(stamp, indent=2) + "\n")
        return
    if args.part == "test" and stamp != json.loads(LOCK.read_bytes()):
        p.error("frozen evaluation or weights changed")
    if not args.log or not args.output or args.output.exists():
        p.error("provide a CSV path and a fresh report path")
    first, n = PARTS[args.part]
    if args.run:
        subprocess.run(
            [str(args.run.resolve()), str(first), str(n), str(args.log)],
            check=True,
            timeout=2700,
        )
    out = report(args.log, first, n)
    out.update(
        split=args.part,
        signature=hashlib.sha256(
            json.dumps(stamp, sort_keys=True).encode()
        ).hexdigest(),
        platform=platform.system(),
        arch=platform.machine(),
        numpy=np.__version__,
        python=platform.python_version(),
    )
    print(
        "Trials",
        out["trials"],
        "difference",
        out["changed"],
        "controls",
        out["unchanged"],
        flush=True,
    )
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
