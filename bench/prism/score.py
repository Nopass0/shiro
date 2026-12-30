"""Audit control lifetimes and summarize all maps, including every incomplete run."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from itertools import groupby
from pathlib import Path

from bench.motion_course import sha
from bench.prism.trial import FAULTS, MODES, jobs


def key(row):
    return int(row["seed"]), int(row["start"]), row["stream"], row["policy"]


def read(path):
    with path.open("r", encoding="ascii") as f:
        yield from csv.DictReader(f)


def check_tick(case, result, wire, ticks):
    _seed, _start, stream, policy = case
    assert key(result) == key(wire) == case
    t = len(ticks)
    assert int(result["ticks"]) == int(wire["frames"]) == t and 1 <= t <= 160
    edges = int(wire["edges"])
    assert 0 <= edges <= 2 * (t + 1) and edges % 2 == 0
    assert 34 * t + 4 * edges == int(wire["bytes"])
    assert re.fullmatch(r"[0-9a-f]{64}", wire["sha256"])
    active = True
    jumps = turning = mistakes = contacts = late = 0
    last_ground = True
    old = 0
    for i, tick in enumerate(ticks, 1):
        assert int(tick["tick"]) == int(tick["valid"]) == i
        assert key(tick) == case
        keys = int(tick["keys"])
        turn = float(tick["dy"])
        tilt = float(tick["dp"])
        armed = bool(int(tick["active"]))
        assert not armed or active
        active = armed
        assert 0 <= keys < 128 and keys & 3 != 3 and keys & 12 != 12
        assert abs(turn) <= 14.01 and abs(tilt) <= 9.01
        moved = bool(keys or turn or tilt)
        if not active or tick["scheduled"] == "0":
            assert not moved
        if stream in FAULTS and i >= 57:
            late += moved
        now = bool(int(tick["ground"]))
        if last_ground and not now and keys & 16:
            jumps += 1
            turning += int(bool(keys & 1) and abs(turn) >= 0.75)
        last_ground = now
        x, y, z = map(float, (tick["x"], tick["y"], tick["z"]))
        assert (
            all(math.isfinite(x) for x in (x, y, z))
            and abs(x) <= 4.201
            and -0.0001 <= y <= 2.30
        )
        assert abs(z - old) < 0.8
        old = z
        contacts += int(tick["collision"])
        mistakes += int(moved and not armed)
    assert jumps == int(result["leaps"]) and turning == int(result["turning_leaps"])
    assert not late and not mistakes and contacts == int(result["blocked"])
    assert 0 <= int(result["gates"]) == int(ticks[-1]["gates"]) <= 3
    finish = int(result["finish"])
    if finish:
        assert int(result["gates"]) == 3 and float(result["progress"]) == 1
        assert finish <= t
    if policy in MODES or policy == "press":
        assert int(result["equal_actions"]) == 0
    if stream in FAULTS:
        stop = int(result["stop"])
        assert t == 76 and 1 <= stop <= (60 if stream == "frozen" else 57)
        # A naturally identical RGB frame just before the freeze can count
        # toward the four consecutive duplicates. Never allow an action after t=56.
    return t


def collect(rows):
    def count(key):
        return sum(int(r[key]) for r in rows)

    return {
        "runs": len(rows),
        "completed": sum(bool(int(r["finish"])) for r in rows),
        "gates": count("gates"),
        "contacts": count("contacts"),
        "blocked": count("blocked"),
        "progress": round(sum(float(r["progress"]) for r in rows) / len(rows), 6),
        "jumps": count("leaps"),
        "move_and_turn_at_takeoff": count("turning_leaps"),
        "ticks": count("ticks"),
        "active": count("actions"),
        "duplicates": count("equal"),
        "duplicate_actions": count("equal_actions"),
        "expired_early": sum(0 < int(r["stop"]) < 57 for r in rows),
    }


def summarize(folder, part):
    groups = defaultdict(list)
    checks = defaultdict(list)
    pairs = defaultdict(dict)
    totals = {"frames": 0, "edges": 0, "bytes": 0}
    expected = list(jobs(part))
    series = read(folder / "runs.csv")
    packets = read(folder / "audit.csv")
    trace = groupby(read(folder / "trace.csv"), key=key)
    assert len(expected) == len(set(expected))
    for case, row, audit, tick in zip(expected, series, packets, trace, strict=True):
        assert tick[0] == case
        check_tick(case, row, audit, list(tick[1]))
        for k in totals:
            totals[k] += int(audit[k])
        seed, start, stream, mode = case
        if stream in FAULTS:
            checks[f"{stream}/{mode}"].append(row)
        else:
            groups[f"{stream}/{mode}"].append(row)
            pairs[seed, start, stream][mode] = {**row, "sha": audit["sha256"]}
    comparison = {}
    for rate in ("20", "10", "mixed", "5"):
        outcomes = []
        identical = 0
        for (seed, start, stream), pair in pairs.items():
            if stream != rate:
                continue
            p = pair["pace"]
            m = pair["learn"]
            identical += p["sha"] == m["sha"]

            def score(r):
                return (int(r["finish"]) > 0, int(r["gates"]), float(r["progress"]))

            outcomes.append(
                (int(p["finish"]) > 0, int(m["finish"]) > 0, score(p), score(m))
            )
        comparison[rate] = {
            "identical_wire_sequences": identical,
            "wins_to_finish": sum(not a and b for a, b, _, _ in outcomes),
            "lost_finishes": sum(a and not b for a, b, _, _ in outcomes),
            "ahead": sum(b > a for _, _, a, b in outcomes),
            "behind": sum(b < a for _, _, a, b in outcomes),
            "equal": sum(a == b for _, _, a, b in outcomes),
        }
    return {
        "stage": part,
        "attempts": len(expected),
        "totals": totals,
        "inputs": json.loads((folder / "config.json").read_text()),
        "evidence": {
            k: sha(folder / k)
            for k in ("runs.csv", "trace.csv", "audit.csv", "jobs.txt")
        },
        "motion": {k: collect(v) for k, v in sorted(groups.items())},
        "comparison": comparison,
        "interrupt": {k: collect(v) for k, v in sorted(checks.items())},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dev", "test"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("report", type=Path)
    options = parser.parse_args()
    with options.report.open("x", encoding="utf8") as out:
        json.dump(
            summarize(options.folder, options.stage), out, indent=2, allow_nan=False
        )
        out.write("\n")
