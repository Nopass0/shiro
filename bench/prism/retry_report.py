"""Aggregate first-pass failures, matched adaptive retries and transfer controls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from bench.prism.coast_report import FILES

HERE = Path("bench/prism")
MODEL = Path("models/motion/lesson.bin")
TRAIN = Path("reports/motion-lesson-training.json")
FROZEN = (
    FILES
    + [
        HERE / name
        for name in (
            "lesson.rs",
            "lesson_fit.py",
            "retry.rs",
            "retry_report.py",
        )
    ]
    + [Path("integrations/prism/src") / name for name in ("lesson.rs", "tutor.rs")]
    + [MODEL, TRAIN]
)
MAPS = "1a47b1fc7be86199eb0c149cfc7991b5c80abf3492dc0b9112aa3f3e1356aca0"
METHODS = ("updates", "frozen", "fixed", "same", "random")
TRANSFER = ("normal", "first", "retained")
INTERRUPTS = {"fault": 60, "cut": 49, "esc": 49}
FIXED = [1, 2, 3]
FREEZE = Path("reports/motion-lesson-freeze.json")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def freeze():
    files = {str(name): sha(name.read_bytes()) for name in FROZEN}
    if files[str(MODEL)] != json.loads(TRAIN.read_text())["model_sha256"]:
        raise ValueError("Unexpected lesson prior")
    return {"maps_sha256": MAPS, "files": files}


def require(condition, message="Bad paired trial"):
    if not condition:
        raise ValueError(message)


def parse(raw):
    rows = []
    for row in csv.DictReader(io.StringIO(raw.decode("ascii"))):
        r = {
            k: (
                float(v)
                if k in ("x", "yaw")
                else v
                if k in ("scenario", "method", "code")
                else int(v)
            )
            for k, v in row.items()
        }
        require(
            0 <= r["arm"] <= 8 and r["rolling"] in (0, 1) and r["phase"] in (0, 1, 2)
        )
        require(r["ticks"] == r["stale"] + r["changed"] and 0 < r["ticks"] <= 160)
        require(
            r["finish"] == 0
            or (
                r["finish"] == r["ticks"]
                and r["stop"] == (160 if r["ticks"] == 160 else 0)
            )
        )
        require(r["finish"] or 0 < r["stop"] <= r["ticks"])
        require(0 <= r["late"] <= r["stale"] and 0 <= r["peak_ns"] <= r["elapsed_ns"])
        require(abs(r["x"]) <= 0.16 and abs(r["yaw"]) <= 1.5)
        rows.append(r)
    require(rows, "Missing replay data")
    return rows


def selected(rows, condition, method):
    return [r for r in rows if r["scenario"] == condition and r["method"] == method]


def key(r):
    return r["seed"], r["rolling"]


def valid(r):
    return r["finish"] > 0 or r["ticks"] == 160 and r["stop"] == 160


def wins(rows, keys):
    values = {k: [0, 0, 0] for k in keys}
    for r in rows:
        a = r["attempt"] - 1
        require(0 <= a < 3)
        values[key(r)][a] = int(r["finish"] != 0)
    return np.array([values[k] for k in keys])


def coverage(values):
    return np.maximum.accumulate(values, axis=1).sum(0).tolist()


def compare(keys, a, b):
    # Sample maps as units. Two starts on the same course stay paired.
    per_map = defaultdict(lambda: [0.0, 0])
    for k, diff in zip(keys, a.astype(float) - b.astype(float), strict=True):
        per_map[k[0]][0] += diff
        per_map[k[0]][1] += 1
    paired = np.array(list(per_map.values()))
    rng = np.random.default_rng(55699)
    samples = []
    for _ in range(40):
        mat = paired[rng.integers(len(paired), size=(500, len(paired)))].sum(1)
        samples.extend(mat[:, 0] / mat[:, 1])
    return {
        "delta": round(float((a.astype(float) - b.astype(float)).mean()), 6),
        "interval": np.quantile(samples, [0.025, 0.975]).round(6).tolist(),
        "better": int(np.sum(a > b)),
        "worse": int(np.sum(a < b)),
    }


def validate(rows, part, ids):
    dev = part == "dev"
    main = ids[:424]
    first = selected(rows, "start", "base")
    require(len(first) == 2 * len(main))
    require({key(r) for r in first} == {(m, b) for m in main for b in (0, 1)})
    require(all(r["arm"] == 0 and r["attempt"] == 0 for r in first))
    failures = sorted(key(r) for r in first if not r["finish"] and valid(r))
    fset = set(failures)
    require(fset)
    original = {key(r): r["code"] for r in first}
    groups = defaultdict(list)
    for r in rows:
        groups[key(r), r["scenario"], r["method"]].append(r)
    handled = 0

    def take(*group):
        nonlocal handled
        records = groups[group]
        handled += len(records)
        return records

    for k in original:
        require(len(take(k, "start", "base")) == 1)
    for k in fset:
        first_choice = None
        retained = None
        for method in METHODS:
            arm_rows = take(k, "retry", method)
            require(
                1 <= len(arm_rows) <= 3
                and [r["attempt"] for r in arm_rows]
                == list(range(1, len(arm_rows) + 1))
            )
            require(all(valid(r) and not r["finish"] for r in arm_rows[:-1]))
            require(
                len(arm_rows) == 3 or arm_rows[-1]["finish"] or not valid(arm_rows[-1])
            )
            arms = [r["arm"] for r in arm_rows]
            if method == "same":
                require(
                    arms == [0, 0, 0]
                    and all(r["code"] == original[k] for r in arm_rows)
                )
            else:
                require(len(arms) == len(set(arms)) and min(arms) > 0)
            if method == "fixed":
                require(arms == FIXED[: len(arms)])
            if method == "updates":
                first_choice = arms[0]
                check = take(k, "check", "repeat")
                retained = 0
                if arm_rows[-1]["finish"]:
                    retained = arms[-1]
                    require(len(check) == 1)
                    for item in ("finish", "code", "arm", "hits", "joint"):
                        require(
                            check[0][item] == arm_rows[-1][item],
                            "Verification mismatch",
                        )
                else:
                    require(not check)
            if method == "frozen":
                require(arms[0] == first_choice)
        for name in ("pose", "phase", "both"):
            starts = None
            for method, arm in zip(TRANSFER, [0, first_choice, retained], strict=True):
                arm_rows = take(k, name, method)
                require([r["attempt"] for r in arm_rows] == [1, 2, 3])
                require(all(r["arm"] == arm for r in arm_rows))
                pos = [(r["x"], r["yaw"], r["phase"]) for r in arm_rows]
                require(starts is None or starts == pos)
                starts = pos
                require(all((name == "pose") == (q[2] == 0) for q in pos))
                require(all((name == "phase") == (q[0] == q[1] == 0) for q in pos))
    if not dev:
        for seed in ids[424:544]:
            k = [k for k in ((seed, 0), (seed, 1)) if groups[k, "transfer", "normal"]]
            require(len(k) == 1)
            a, b = [take(k[0], "transfer", method) for method in ("normal", "foreign")]
            require(len(a) == len(b) == 1 and a[0]["arm"] == 0)
            require((a[0]["yaw"], a[0]["x"]) == (b[0]["yaw"], b[0]["x"]))
        for seed in ids[544:]:
            k = [k for k in ((seed, 0), (seed, 1)) if groups[k, "20", "normal"]]
            require(len(k) == 1)
            for name in ("20", "10", "mixed", *INTERRUPTS):
                a, b = [take(k[0], name, method) for method in ("normal", "forced")]
                require(len(a) == len(b) == 1 and a[0]["arm"] == 0 and b[0]["arm"] > 0)
                require((a[0]["yaw"], a[0]["x"]) == (b[0]["yaw"], b[0]["x"]))
    require(handled == len(rows), "Unexpected or missing records")
    return failures


def wall(rows):
    # Unique timing for updates under this policy. Matched baselines may use
    # cached control rolls, so never use this for inter-policy speed claims.
    vals = np.asarray([r["update_ns"] / 1000 for r in rows])
    return {
        "wall_per_step_us": round(
            sum(r["elapsed_ns"] for r in rows) / sum(r["ticks"] for r in rows) / 1000, 3
        ),
        "peak_step_us": round(max(r["peak_ns"] for r in rows) / 1000, 3),
        "selection_update_us_p50_p95_max": np.quantile(vals, [0.5, 0.95, 1])
        .round(3)
        .tolist(),
    }


def summarize(raw, part, maps):
    require(sha(maps) == MAPS, "Unexpected obstacle set")
    ids = [int(line.split(b",")[0]) for line in maps.splitlines()]
    require(len(set(ids)) == 624)
    if part == "dev":
        ids = list(range(941281, 941361))
    rows = parse(raw)
    keys = validate(rows, part, ids)
    first = selected(rows, "start", "base")
    retained = selected(rows, "check", "repeat")
    adaptive = selected(rows, "retry", "updates")
    n = len(keys)
    out = {
        "part": part,
        "csv_sha256": sha(raw),
        "maps_sha256": MAPS,
        "logical_rows": len(rows),
        "initial": len(first),
        "finish": sum(bool(r["finish"]) for r in first),
        "eligible_failures": n,
        "interrupted_starts": sum(not valid(r) for r in first),
        "verification_replays": len(retained),
        "combined_success": sum(bool(r["finish"]) for r in first) + len(retained),
        "steps_with_unsafe_commands": sum(r["late"] for r in rows),
        "retry": {},
        "comparison": {},
        "stability": {},
        "update_cost": wall(adaptive),
    }
    counts = {}
    for method in METHODS:
        r = selected(rows, "retry", method)
        attempts = wins(r, keys)
        counts[method] = np.maximum.accumulate(attempts, axis=1)
        out["retry"][method] = {
            "success_by_attempt": coverage(attempts),
            "trials": len(r),
            "interruptions": sum(not valid(q) for q in r),
            "successes_without_contacts": sum(
                bool(q["finish"]) and q["hits"] == 0 for q in r
            ),
            "live_jumps_with_turn": sum(q["joint"] for q in r),
            "contacts": sum(q["hits"] for q in r),
        }
    for name in ("fixed", "random", "frozen"):
        out["comparison"][name] = [
            compare(keys, counts["updates"][:, i], counts[name][:, i]) for i in range(3)
        ]
    for name in ("pose", "phase", "both"):
        v = {}
        record = {}
        for method in TRANSFER:
            r = selected(rows, name, method)
            v[method] = wins(r, keys)
            record[method] = {
                "attempts": v[method].sum(0).tolist(),
                "cumulative": coverage(v[method]),
                "interruptions": sum(not valid(q) for q in r),
            }
        record["retained_vs_normal_first"] = compare(
            keys, v["retained"][:, 0], v["normal"][:, 0]
        )
        record["retained_vs_normal_three"] = compare(
            keys, v["retained"].max(1), v["normal"].max(1)
        )
        out["stability"][name] = record
    if part == "dev":
        return out
    perf = {}
    for name in ("20", "10", "mixed", *INTERRUPTS):
        r = selected(rows, name, "normal")
        v = selected(rows, name, "forced")
        perf[name] = {
            "n": len(r),
            "normal": sum(bool(t["finish"]) for t in r),
            "forced": sum(bool(t["finish"]) for t in v),
            "different_path": sum(
                x["code"] != y["code"] for x, y in zip(r, v, strict=True)
            ),
            "wrong_stop": sum(x["stop"] != INTERRUPTS[name] for x in r + v)
            if name in INTERRUPTS
            else 0,
        }
    out["schedules"] = perf
    normal, foreign = [selected(rows, "transfer", m) for m in ("normal", "foreign")]
    out["cross_layout"] = {
        "n": len(normal),
        "available": sum(r["arm"] != 0 for r in foreign),
        "normal": sum(r["finish"] != 0 for r in normal),
        "foreign": sum(r["finish"] != 0 for r in foreign),
        "better": sum(
            not u["finish"] and bool(v["finish"])
            for u, v in zip(normal, foreign, strict=True)
        ),
        "worse": sum(
            bool(u["finish"]) and not v["finish"]
            for u, v in zip(normal, foreign, strict=True)
        ),
    }
    out["checks"] = {
        "at_least_60_complete_failures": n >= 60,
        "over_60pct_recovered": len(retained) > 0.6 * n,
        "first_beats_random": out["comparison"]["random"][0]["interval"][0] > 0,
        "within_8pp_of_fixed": out["comparison"]["fixed"][2]["delta"] >= -0.08,
        "pose_and_phase_vs_normal": all(
            out["stability"][name]["retained_vs_normal_first"]["delta"] >= 0.1
            for name in ("pose", "phase", "both")
        ),
        "safe_interrupts": all(not r["wrong_stop"] for r in perf.values())
        and not out["steps_with_unsafe_commands"],
        "untouched_elsewhere": all(
            not perf[n]["different_path"] for n in ("20", "10", "mixed", "fault")
        ),
    }
    out["approved"] = all(out["checks"].values())
    out["feedback_beats_frozen_at_two"] = (
        out["comparison"]["frozen"][1]["interval"][0] > 0
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("dev", "held"))
    parser.add_argument("raw", type=Path)
    parser.add_argument("maps", type=Path)
    args = parser.parse_args()
    freeze_record = freeze()
    if args.part == "held":
        require(
            json.loads(FREEZE.read_text()) == freeze_record, "Code or weights changed"
        )
    report = summarize(args.raw.read_bytes(), args.part, args.maps.read_bytes())
    if args.part == "dev":
        with FREEZE.open("x") as f:
            json.dump(freeze_record, f, indent=2)
            f.write("\n")
    target = Path(f"reports/motion-lesson-{args.part}.json")
    with target.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report.get("checks", report["retry"]))
