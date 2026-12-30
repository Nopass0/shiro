"""Sealed RGB pursuit evaluation, paired by map. Actions remain virtual."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np

BASE = Path("integrations/chase")
MOTOR = Path("models/motion/chase_motor.bin")
EYES = Path("models/motion/chase_watch.bin")
LOCK = Path("reports/motion-chase-freeze.json")
REPORT = Path("reports/motion-chase.json")
SOURCES = [
    BASE / "check.rs",
    BASE / "runner.rs",
    BASE / "coach.rs",
    BASE / "optical_test.rs",
    *(
        BASE / "src" / (n + ".rs")
        for n in ["scene", "draw", "policy", "trial", "calibrate", "sight", "tests"]
    ),
    MOTOR,
    EYES,
    Path("models/motion/chase_sight.bin"),
    Path("bench/motion_chase_report.py"),
]
COMPILE = ["rustc", "--edition=2021", "-O", "-Ctarget-cpu=x86-64"]
NORMAL = 480101
HARD = 590101
GUARD = 700101
FRACTIONS = ["Full", "Half", "Mixed", "Slow"]
CAMERAS = ["default", "shift", "low", "high", "ramp"]
ORDINARY_COUNT = 64
ROBUST_COUNT = 48
NEGATIVE_COUNT = 32
OUT_FIELDS = ["seed", "hard", "rate", "drive", "mode", "ticks", "done", "goals", "wrong", "tags", "springs", "joint", "moved", "lateral", "degrees", "first", "guided", "views", "selected", "bad", "old", "unobserved", "stale", "missing", "longest", "switched", "switch_at", "delay", "abandoned", "stop_time", "p50", "p95", "peak", "sig", "interrupted", "repeated", "omitted", "on_run", "switched_within", "turnaway", "updates", "changed_action", "acquire", "deadline", "slow_steps"]
CONDITIONS = {}
CONDITIONS["standard"] = (
    NORMAL,
    ORDINARY_COUNT,
    0,
    FRACTIONS,
    ["Colour", "Reflex", "Chase", "Local", "Steady"],
    ["route"],
    "default",
)
CONDITIONS["command"] = (
    NORMAL,
    ORDINARY_COUNT,
    0,
    FRACTIONS,
    ["Steady"],
    ["switch"],
    "default",
)
for camera in CAMERAS:
    drives = (
        ["Chase", "Steady", "Align"]
        if camera in ("default", "ramp")
        else ["Chase", "Steady"]
    )
    CONDITIONS["optics_" + camera] = (
        HARD,
        ROBUST_COUNT,
        1,
        FRACTIONS,
        drives,
        ["route"],
        camera,
    )
CONDITIONS["redirect"] = (
    HARD,
    ROBUST_COUNT,
    1,
    FRACTIONS,
    ["Steady"],
    ["switch"],
    "ramp",
)
CONDITIONS["signals"] = (
    GUARD,
    NEGATIVE_COUNT,
    1,
    [*FRACTIONS, "Drop"],
    ["Steady"],
    ["freeze", "black", "hidden"],
    "ramp",
)
CONDITIONS["stream"] = (
    GUARD,
    NEGATIVE_COUNT,
    1,
    ["Mixed", "Drop"],
    ["Steady"],
    ["route", "switch"],
    "ramp",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return (
        json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    ).encode()


def expected(spec):
    start, n, hard, rates, pilots, modes, _ = spec
    return set(itertools.product(range(start, start + n), [hard], rates, pilots, modes))


def protocol():
    return json.loads(
        canonical(
            {
                "task": "Intercept three distinct moving targets from RGB and a command. Independent arenas. No external input.",
                "protocol": 1,
                "assets": {str(path): sha(path.read_bytes()) for path in SOURCES},
                "build": COMPILE,
                "conditions": CONDITIONS,
                "attempts": sum(len(expected(spec)) for spec in CONDITIONS.values()),
                "change": "Request the other glyph with the same hue the tick after first forward motion, at the latest on tick 36. Compare against old command on a cloned pilot and the exact same frame.",
                "time": "20 Hz simulation. 300 ticks. Movement applies only for a fresh callback. Latency is p50/p95 per attempt and absolute peak in microseconds.",
                "gate": {
                    "normal_completion_each_20_10_variable": 0.90,
                    "normal_completion_5": 0.75,
                    "normal_redirect_overall": 0.80,
                    "perturbed_completion_overall": 0.7,
                    "off_target_attempts": 0,
                    "hidden_tags_or_jumps": 0,
                    "stale_commands": 0,
                    "freeze_and_black_stop_ticks": 4,
                    "first_new_frame_respects_current_goal": 1.0,
                    "changed_action_fraction_among_in_flight_commands": 0.65,
                    "at_least_one_combined_movement_turn_jump_fraction": 0.70,
                    "retarget_abandoned_goal_tags": 0,
                    "callback_drop_parity": 1.0,
                },
                "holdouts": "No launch until the manifest is committed. No threshold changes on these trials. Any failed gate remains visible.",
            }
        )
    )


def parse(raw, spec):
    table = csv.DictReader(raw.decode("ascii").splitlines())
    if table.fieldnames != OUT_FIELDS:
        raise ValueError("Unexpected metric columns")
    keys = expected(spec)
    out = {}
    for row in table:
        if None in row or not all(row.values()) or len(row["sig"]) != 16:
            raise ValueError("Broken or incomplete record")
        int(row["sig"], 16)
        for k, v in row.items():
            if k in ("rate", "drive", "mode", "sig"):
                continue
            n = float(v) if k in ("p50", "p95", "peak", "degrees") else int(v)
            if not math.isfinite(n) or n < 0:
                raise ValueError("Invalid value")
            row[k] = n
        key = tuple(row[k] for k in OUT_FIELDS[:5])
        if key not in keys or key in out:
            raise ValueError("Unexpected or repeated attempt")
        if not (
            1 <= row["ticks"] <= 300
            and row["views"] + row["missing"] == row["ticks"]
            and row["repeated"] + row["omitted"] == row["missing"]
            and row["goals"] <= row["tags"] <= row["views"]
            and row["goals"] <= 3
            and row["done"] == int(row["goals"] == 3)
            and row["p50"] <= row["p95"] <= row["peak"]
            and row["wrong"] + row["goals"] <= row["tags"]
            and row["joint"] <= row["springs"]
            and row["selected"] <= row["views"]
            and row["bad"] <= row["selected"]
        ):
            raise ValueError("Contradictory metrics")
        out[key] = row
    if out.keys() != keys:
        raise ValueError("Missing attempts")
    return out


def stats(rows):
    n = len(rows)
    x = lambda key: np.array([r[key] for r in rows])
    total = lambda k: int(x(k).sum())
    s = {"n": n}
    for key in [
        "done",
        "goals",
        "tags",
        "wrong",
        "joint",
        "springs",
        "lateral",
        "views",
        "bad",
        "selected",
        "unobserved",
        "missing",
        "repeated",
        "omitted",
        "guided",
        "updates",
        "stale",
        "interrupted",
        "deadline",
        "slow_steps",
    ]:
        s[key] = total(key)
    s["missed"] = s["tags"] - s["wrong"] - s["goals"]
    s["attempts_with_joint"] = int((x("joint") > 0).sum())
    s["mean_ticks"] = round(float(x("ticks").mean()), 3)
    s["mean_turn_degrees"] = round(float(x("degrees").mean()), 3)
    s["medians_us"] = [round(float(np.median(x(k))), 3) for k in ("p50", "p95")]
    s["peak_us"] = float(x("peak").max())
    if rows[0]["mode"] == "switch":
        s["in_flight"] = total("on_run")
        s["command_correct"] = total("turnaway")
        s["changed_actions_in_flight"] = int((x("changed_action") * x("on_run")).sum())
        s["abandoned"] = total("abandoned")
        s["new_target_seen"] = int((x("acquire") > 0).sum())
        s["mean_to_reach_or_end_plus_one"] = round(float(x("delay").mean()), 3)
        s["max_wait_for_command_frame"] = int(x("switched_within").max())
    if rows[0]["mode"] in ["freeze", "black"]:
        s["timely"] = int(((x("interrupted") == 1) & (x("stop_time") == 4)).sum())
    return s


def paired(rows, left, right):
    maps = sorted({r["seed"] for r in rows})
    width = max(r["seed"] for r in rows) - maps[0] + 1
    assert len(maps) == width
    pair = {}
    for r in rows:
        if r["drive"] not in (left, right):
            continue
        key = r["seed"], r["rate"], r["mode"]
        pair.setdefault(key, {})[r["drive"]] = r
    result = {}
    rng = np.random.default_rng(65910)
    bootstrap = rng.integers(0, len(maps), (4096, len(maps)))
    for k in ("done", "ticks", "tags"):
        diffs = [[] for _ in maps]
        for (seed, _, _), q in pair.items():
            diffs[seed - maps[0]].append(q[right][k] - q[left][k])
        arr = np.asarray(diffs)
        means = arr.mean(1)[bootstrap].mean(1)
        result[k] = {
            "mean_delta": round(float(arr.mean()), 6),
            "ci95_map_bootstrap": np.quantile(means, [0.025, 0.975]).round(6).tolist(),
            "more": int((arr > 0).sum()),
            "less": int((arr < 0).sum()),
        }
    return result


def evaluate(trials):
    if trials.keys() != CONDITIONS.keys():
        raise ValueError("Incomplete experiment")
    details = {}
    comparisons = {}
    selected = []
    for condition, spec in CONDITIONS.items():
        _, _, _, rates, drives, modes, _ = spec
        rows = list(trials[condition].values())
        if trials[condition].keys() != expected(spec):
            raise ValueError("Missing records")
        details[condition] = {}
        for drive, mode in itertools.product(drives, modes):
            q = [r for r in rows if r["drive"] == drive and r["mode"] == mode]
            if drive == "Steady":
                selected += q
            details[condition][drive + "_" + mode] = {
                rate: stats([r for r in q if r["rate"] == rate]) for rate in rates
            }
        if len(drives) > 1:
            comparisons[condition] = {
                d + "_to_Steady": paired(rows, d, "Steady")
                for d in drives
                if d != "Steady"
            }
    gate = protocol()["gate"]
    checks = {}
    normal = details["standard"]["Steady_route"]
    for rate, s in normal.items():
        threshold = gate[
            "normal_completion_5"
            if rate == "Slow"
            else "normal_completion_each_20_10_variable"
        ]
        checks["three_targets_" + rate] = s["done"] / s["n"] >= threshold
    checks["simultaneous"] = (
        sum(s["attempts_with_joint"] for s in normal.values())
        / sum(s["n"] for s in normal.values())
        >= gate["at_least_one_combined_movement_turn_jump_fraction"]
    )
    redirect = details["command"]["Steady_switch"]
    checks["redirect"] = (
        sum(s["done"] for s in redirect.values())
        / sum(s["n"] for s in redirect.values())
        >= gate["normal_redirect_overall"]
    )
    stress = [
        s
        for name, d in details.items()
        if name.startswith("optics_")
        for s in d["Steady_route"].values()
    ]
    checks["robust"] = (
        sum(s["done"] for s in stress) / sum(s["n"] for s in stress)
        >= gate["perturbed_completion_overall"]
    )
    checks["off_target"] = (
        sum(r["wrong"] for r in selected) <= gate["off_target_attempts"]
    )
    checks["stale"] = sum(r["stale"] for r in selected) <= gate["stale_commands"]
    checks["absent"] = (
        sum(r["springs"] + r["tags"] for r in selected if r["mode"] == "hidden")
        <= gate["hidden_tags_or_jumps"]
    )
    checks["stops"] = all(
        r["interrupted"] == 1 and r["stop_time"] == gate["freeze_and_black_stop_ticks"]
        for r in selected
        if r["mode"] in ("freeze", "black")
    )
    swaps = [r for r in selected if r["mode"] == "switch"]
    checks["abandoned"] = (
        sum(r["abandoned"] for r in swaps) <= gate["retarget_abandoned_goal_tags"]
    )
    checks["command"] = (
        sum(int(r["turnaway"] == 1 and 1 <= r["switched_within"] <= 4) for r in swaps)
        / len(swaps)
        >= gate["first_new_frame_respects_current_goal"]
    )
    running = [r for r in swaps if r["on_run"]]
    checks["counterfactual"] = (
        bool(running)
        and sum(r["changed_action"] for r in running) / len(running)
        >= gate["changed_action_fraction_among_in_flight_commands"]
    )
    mixed_pairs = 0
    equal = 0
    for d in [trials["stream"], trials["signals"]]:
        for (seed, hard, rate, drive, mode), r in d.items():
            if rate == "Mixed":
                mixed_pairs += 1
                equal += int(r["sig"] == d[seed, hard, "Drop", drive, mode]["sig"])
    checks["callbacks"] = equal / mixed_pairs >= gate["callback_drop_parity"]
    failed_samples = [
        {
            k: r[k]
            for k in (
                "seed",
                "rate",
                "mode",
                "ticks",
                "done",
                "goals",
                "wrong",
                "stale",
                "sig",
            )
        }
        for r in selected
        if r["wrong"] or r["stale"] or r["abandoned"]
    ]
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "profiles": details,
        "comparisons": comparisons,
        "callback_parity": [equal, mixed_pairs],
        "attempts": sum(map(len, trials.values())),
        "candidate_attempts": len(selected),
        "peak_decision_us": max(r["peak"] for r in selected),
        "first_or_late_unsafe": failed_samples[:24],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--output", type=Path, default=REPORT)
    p.add_argument("--work", type=Path)
    a = p.parse_args()
    ref = protocol()
    if a.freeze:
        with LOCK.open("xb") as f:
            f.write(canonical(ref))
        return
    if ref != json.loads(LOCK.read_bytes()):
        raise ValueError("The locked sources, schedules or weights changed")
    if a.output.exists():
        raise ValueError("Refusing to replace any report")
    with tempfile.TemporaryDirectory() as tmp:
        work = a.work or Path(tmp)
        if a.work:
            work.mkdir(parents=True, exist_ok=True)
        exe = work / "arena-check"
        subprocess.run([*COMPILE, BASE / "check.rs", "-o", exe], check=True)
        trials = {}
        digests = {}
        for group, spec in CONDITIONS.items():
            first, n, hard, rates, controllers, modes, view = spec
            path = work / (group + ".csv")
            if not path.is_file():
                temp = path.with_suffix(".csv.pending")
                with temp.open("wb") as f:
                    subprocess.run(
                        [
                            exe,
                            "eval",
                            MOTOR,
                            str(first),
                            str(n),
                            str(hard),
                            ",".join(rates),
                            ",".join(controllers),
                            ",".join(modes),
                            view,
                            EYES,
                        ],
                        stdout=f,
                        check=True,
                    )
                temp.rename(path)
            raw = path.read_bytes()
            trials[group] = parse(raw, spec)
            digests[group] = sha(raw)
            print(group, len(trials[group]), "ok", flush=True)
        result = evaluate(trials)
        result["environment"] = {
            "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
            "platform": platform.platform(),
            "threads": 1,
        }
        result["manifest_sha256"] = sha(LOCK.read_bytes())
        result["sources_sha256"] = digests
        with a.output.open("xb") as f:
            f.write(canonical(result))
        print(result["attempts"], result["checks"], result["passed"])


if __name__ == "__main__":
    main()
