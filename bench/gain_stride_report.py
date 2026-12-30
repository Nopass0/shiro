"""Verify complete slowdowns, accepted controls and paired held-out outcomes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from collections import Counter
from itertools import groupby
from math import isfinite
from pathlib import Path

import numpy as np

from bench.gain_report import FILES, ROOT, require
from bench.gain_stride_fit import COUNT, FIRST

LOCK = ROOT / "reports/gain-stride-freeze.json"
WEIGHTS = ROOT / "models/gain_stride.bin"
PARTS = {"dev": (1371909, 8), "test": (1682009, 48)}
DEV = (("Normal", "Slow", "Echo", "Delay"), ("Fixed(5)", "Learned", "Fixed(6)"))
TEST = ("Normal", "Slow", "Fixed(6)", "Learned")
FIELDS = [
    "seed",
    "init",
    "delay",
    "mode",
    "gain",
    "tick",
    "order",
    "shift",
    "slow",
    "normal",
    "fresh",
    "goal",
    "done",
    "raw",
    "mask",
    "yaw",
    "jumps",
    "bars",
    "faults",
    "gusts",
    "knocks",
    "next",
    "state",
]
KEYS = FIELDS[:5]
GAINS = (1.0, 0.5, 2.0)
ORDERS = {19: 1, 81: 2, 106: 3, 143: 1}
STATES = {"Complete", "WrongGate", "Edge", "Timeout"}


def signature():
    names = (
        *FILES[1:],
        "bench/gain_stride.rs",
        "bench/gain_stride_brain.rs",
        "bench/gain_stride_train.rs",
        "bench/gain_stride_fit.py",
        "bench/gain_stride_report.py",
        "shira/optim.py",
        "models/gain_stride.bin",
    )
    hashes = {}
    for name in names:
        data = (ROOT / name).read_bytes()
        if name.endswith((".rs", ".py")):
            data = data.replace(b"\r\n", b"\n")
        hashes[name] = hashlib.sha256(data).hexdigest()
    return {
        "files": hashes,
        "train": [FIRST, COUNT],
        "dev": list(PARTS["dev"]),
        "test": list(PARTS["test"]),
        "modes": list(TEST),
    }


def mix(start):
    x = (start * 1664525 + 1013904223) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    x = ((x ^ (x >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    return x ^ (x >> 16)


def changes(seed):
    shift = 52 + mix((seed * 97513) ^ 0xB513776C) % 25
    slow = 42 + mix(seed ^ 0x9CBADC43) % 42
    return shift, slow, slow + 49 + mix(seed ^ 0x0A0B3AAC) % 27


def stream(path):
    with path.open("r", encoding="ascii", newline="") as f:
        data = csv.reader(f)
        require(next(data, []) == FIELDS, "bad heading")
        for values in data:
            require(len(values) == len(FIELDS), "incomplete event")
            record = {}
            for name, x in zip(FIELDS, values, strict=True):
                if name in ("mode", "state"):
                    record[name] = x
                elif name in ("gain", "yaw"):
                    record[name] = float(x)
                    require(isfinite(record[name]), "nonfinite")
                else:
                    record[name] = int(x)
            yield record


def key(r):
    return tuple(r[k] for k in KEYS)


def schedule(first, n, modes):
    for seed in range(first, first + n):
        for init in (0, 1):
            for delay in (2, 0):
                for gain in GAINS:
                    for mode in modes:
                        yield (seed, init, delay, mode, gain)


def verify(rows):
    seed, init, _delay, mode, _gain = key(rows[0])
    shift, slow, normal = changes(seed)
    require(0 < len(rows) <= 460 and rows[-1]["state"] in STATES, "missing terminal")
    goal = init
    alternate = pending = False
    last = {k: 0 for k in ["done", "jumps", "bars", "faults", "gusts", "knocks"]}
    result = Counter()
    previous_view = -4
    blocked = 0
    due = None
    release = None
    for i, r in enumerate(rows):
        require(r["tick"] == i and r["order"] == ORDERS.get(i, 0), "clock or command")
        require(
            (r["shift"], r["slow"], r["normal"]) == (shift, slow, normal),
            "incorrect perturbation",
        )
        require(r["state"] == "Running" or i + 1 == len(rows), "early terminal")
        require((r["state"] == "Complete") == (r["done"] == 6), "fictitious finish")
        if r["state"] == "Timeout":
            require(i == 459, "timeout")
        require(r["fresh"] in (0, 1), "camera flag")
        if r["fresh"]:
            previous_view = i
        require(i - previous_view < 4, "stale camera")
        require(r["goal"] == goal, "wrong prior goal")
        if r["order"]:
            alternate = r["order"] == 1
            pending = r["order"] == 3
            result["tokens"] += 1
        delta = {k: r[k] - j for k, j in last.items()}
        require(
            set(delta.values()) <= {0, 1} and delta["bars"] <= delta["done"],
            "event counters",
        )
        if delta["done"] and r["state"] == "Running" and (pending or alternate):
            goal ^= 1
            pending = False
            result["switches"] += 1
        require(goal == r["next"], "ignored or spurious goal")
        raw, mask = r["raw"], r["mask"]
        require(
            0 <= raw < 64 and 0 <= mask < 64 and abs(r["yaw"]) <= 14, "actuator domain"
        )
        restricted = slow <= i < normal and mode != "Normal"
        baseline = (raw & ~32) if restricted else raw
        require(not ((mask ^ baseline) & ~16), "unrelated actuator changed")
        if mode in ("Normal", "Slow", "Echo"):
            require(mask == baseline, "jump changed without adapter")
        else:
            if (
                raw & 16
                and blocked >= 3
                and due is None
                and (release is None or i >= release)
            ):
                release = i + 8
                if mode == "Learned":
                    due = -1
                else:
                    due = i + {"Delay": 3, "Fixed(5)": 5, "Fixed(6)": 6}[mode]
                result["adapter_requests"] += 1
            if due == -1:
                require(i < release or bool(mask & 16), "missed neural deadline")
                if mask & 16:
                    result["wait_ticks"] += i + 8 - release
                    due = None
            elif due is not None:
                require(bool(mask & 16) == (due == i), "incorrect fixed wait")
                if i == due:
                    result["wait_ticks"] += i + 8 - release
                    due = None
            elif blocked >= 3 and release is not None and i < release:
                require(not (mask & 16), "early repetition")
            else:
                require(mask == baseline, "unknown jump")
        if restricted and raw & 32:
            blocked += 1
            result["denied"] += 1
        else:
            blocked = 0
        if delta["jumps"]:
            require(mask & 16, "no launch action")
            result["walk_launch"] += int(restricted)
            result["forward_turn_launch"] += int(
                bool(mask & 1) and abs(r["yaw"]) >= 1.0
            )
            result["sprint_turn_launch"] += int(
                (mask & 33) == 33 and abs(r["yaw"]) >= 1.0
            )
        last = {k: r[k] for k in delta}
        result["views"] += r["fresh"]
        if i >= normal:
            result["recovered_ticks"] += 1
            if delta["done"]:
                result["gates_after_recovery"] += 1
    r = rows[-1]
    result.update(last)
    result.update(
        {
            "runs": 1,
            "ticks": len(rows),
            "all_tokens": int(result["tokens"] == 4),
            "finished_before_recovery": int(len(rows) <= normal),
            "goal_misses": int(r["state"] == "WrongGate"),
            "touches_after_slowdown": max(
                0, r["faults"] - rows[min(normal, len(rows)) - 1]["faults"]
            ),
            "contact_runs": int(bool(r["faults"])),
            "clean": int(r["state"] == "Complete" and r["faults"] == 0),
            "adapter_runs": int(result["adapter_requests"] > 0),
            "denied_runs": int(result["denied"] > 0),
            r["state"]: 1,
        }
    )
    return result


def gather(path, first, n, modes):
    order = schedule(first, n, modes)
    result = {}
    for k, g in groupby(stream(path), key):
        require(next(order, None) == k, "episode order")
        rows = list(g)
        stats = verify(rows)
        onset = rows[0]["slow"]
        before = hashlib.sha256()
        for r in rows[:onset]:
            before.update(repr(tuple(r[name] for name in FIELDS[5:])).encode("ascii"))
        result[k] = (stats, before.digest())
    require(next(order, None) is None, "incomplete trial list")
    return result


def paired(sample, base, new):
    # One resampling unit per *route*. Twelve variants sharing geometry
    # must not count as twelve independent draws.
    delta = Counter()
    by_seed = Counter()
    for (s, i, d, m, g), (r, _) in sample.items():
        if m != base:
            continue
        other = sample[s, i, d, new, g][0]
        delta[f"{r['clean']}{other['clean']}"] += 1
        by_seed[s] += other["clean"] - r["clean"]
    values = np.array(list(by_seed.values())) / 12.0
    resampled = (
        np.random.default_rng(7561)
        .choice(values, size=(10000, len(values)))
        .mean(axis=1)
    )
    ci = np.quantile(resampled, [0.025, 0.975])
    return {
        "absent_both": delta["00"],
        "loss": delta["10"],
        "gain": delta["01"],
        "success_both": delta["11"],
        "delta_pp": round(float(values.mean() * 100), 3),
        "cluster_bootstrap_95pp": np.round(ci * 100, 3).tolist(),
    }


def describe(entries, modes):
    out = {}
    for m in modes:
        runs = [r for k, (r, _) in entries.items() if k[3] == m]
        t = Counter()
        for r in runs:
            t.update(r)
        summary = dict(sorted(t.items()))
        summary["clean_pct"] = round(t["clean"] / t["runs"] * 100, 3)
        out[m] = summary
    return out


def analyze(part, paths):
    first, n = PARTS[part]
    groups = DEV if part == "dev" else (TEST,)
    require(len(groups) == len(paths), "log count")
    sample = {}
    for path, modes in zip(paths, groups, strict=True):
        sample.update(gather(path, first, n, modes))
    for (s, i, d, _, g), (_, before) in sample.items():
        require(sample[s, i, d, "Normal", g][1] == before, "mismatch before slowdown")
    modes = sum(groups, ())
    count = sum(r["ticks"] for r, _ in sample.values())
    sha = []
    for log in paths:
        with log.open("rb") as f:
            sha.append(hashlib.file_digest(f, "sha256").hexdigest())
    return {
        "split": part,
        "runs": len(sample),
        "ticks": count,
        "signature": hashlib.sha256(
            json.dumps(signature(), sort_keys=True).encode()
        ).hexdigest(),
        "source_sha256": sha,
        "platform": platform.system(),
        "all": describe(sample, modes),
        "slow_versus_normal": paired(sample, "Normal", "Slow"),
        "paired": {m: paired(sample, m, "Learned") for m in modes if m != "Learned"},
        "delay_ms": {
            str(d * 50): describe({k: v for k, v in sample.items() if k[2] == d}, modes)
            for d in (0, 2)
        },
        "sensitivity": {
            str(g): describe({k: v for k, v in sample.items() if k[4] == g}, modes)
            for g in GAINS
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("split", choices=("dev", "freeze", "test"))
    ap.add_argument("--output", type=Path)
    ap.add_argument("--csv", type=Path, nargs="+")
    ap.add_argument("--run", type=Path)
    a = ap.parse_args()
    if a.split == "freeze":
        with LOCK.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(signature(), indent=2) + "\n")
        return
    if not a.output or a.output.exists() or not a.csv:
        ap.error("use a new output path and CSV inputs")
    if a.split == "test":
        require(
            signature() == json.loads(LOCK.read_bytes()), "model or protocol changed"
        )
    if a.run:
        schedules = (
            ["base,slow,echo,delay", "5,learned,6"]
            if a.split == "dev"
            else ["base,slow,6,learned"]
        )
        first, n = PARTS[a.split]
        for path, opts in zip(a.csv, schedules, strict=True):
            subprocess.run(
                [
                    str(a.run.resolve()),
                    str(WEIGHTS),
                    str(first),
                    str(n),
                    str(path),
                    opts,
                ],
                check=True,
            )
    report = analyze(a.split, a.csv)
    with a.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    for k, v in report["all"].items():
        print(k, v["runs"], v["clean"], v["clean_pct"])


if __name__ == "__main__":
    main()
