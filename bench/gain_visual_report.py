"""Paired endpoint, speech-token and action audits for the visual jump model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from collections import Counter
from itertools import groupby, product
from math import floor, isfinite
from pathlib import Path

import numpy as np

from bench.gain_report import FILES, ROOT, require
from bench.gain_stride_report import mix
from bench.gain_visual_fit import APEX, COUNT, FIRST

PARTS = {"dev": (1371909, 5), "test": (1941517, 36)}
LOCK = ROOT / "reports/gain-visual-freeze.json"
TRAIN = ROOT / "reports/gain-visual-train.json"
WEIGHTS = ROOT / "models/gain_visual.bin"
METHODS = ("Raw", "Fixed", "Fixed3", "Time", "Visual", "Echo")
FIELDS = [
    "seed",
    "initial",
    "lag",
    "loss",
    "method",
    "start",
    "end",
    "phase",
    "shift",
    "gain",
    "tick",
    "order",
    "goal",
    "fresh",
    "raw",
    "mask",
    "yaw",
    "next",
    "wait",
    "eta",
    "risk",
    "done",
    "jumps",
    "bars",
    "faults",
    "gusts",
    "state",
]
GROUP = ("seed", "initial", "lag", "loss")
POLICY = "Time"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature():
    names = [
        *FILES[1:],
        "shira/optim.py",
        "bench/gain_stride_report.py",
        "bench/gain_visual.rs",
        "bench/gain_visual_train.rs",
        "src/voxel/slalom_timer.rs",
        "bench/gain_visual_fit.py",
        "bench/gain_visual_report.py",
        "models/gain_visual.bin",
        "reports/gain-visual-train.json",
    ]
    s = {}
    for name in names:
        blob = (ROOT / name).read_bytes()
        s[name] = hashlib.sha256(
            blob if name.endswith(".bin") else blob.replace(b"\r\n", b"\n")
        ).hexdigest()
    return {
        "train": [FIRST, COUNT],
        "dev": list(PARTS["dev"]),
        "test": list(PARTS["test"]),
        "methods": list(METHODS),
        "primary": POLICY,
        "sha256": s,
    }


def rows(path):
    with path.open(encoding="ascii", newline="") as f:
        data = csv.reader(f)
        require(next(data, []) == FIELDS, "header")
        for raw in data:
            r = {}
            for field, v in zip(FIELDS, raw, strict=True):
                if field in ("method", "state"):
                    r[field] = v
                elif field in ("eta", "risk", "yaw", "gain"):
                    r[field] = float(v)
                    require(isfinite(r[field]), "nonfinite")
                else:
                    r[field] = int(v)
            yield r


def conditions(seed, init, lag):
    x = seed ^ 0x3A4B0F71

    def draw():
        nonlocal x
        y = mix(x)
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        return y

    start = 30 + draw() % 48
    end = start + 51 + draw() % 56
    phase = draw() % 3
    jitter = draw()
    shift = 42 + draw() % 59
    multiplier = (1.0, 0.5, 2.0)[(seed + init + lag // 2) % 3]
    orders = {
        13 + jitter % 12: 1,
        59 + jitter % 24: 2,
        92 + jitter % 26: 3,
        124 + jitter % 37: 1,
    }
    return start, end, phase, shift, multiplier, orders


def assess(seq, cutoff):
    first = seq[0]
    seed, initial, lag, loss = (first[k] for k in GROUP)
    method = first["method"]
    start, end, phase, shift, multiplier, orders = conditions(seed, initial, lag)
    require(
        0 < len(seq) <= 460
        and seq[-1]["state"] in {"WrongGate", "Edge", "Timeout", "Complete"},
        "terminal",
    )
    result = Counter()
    hold = 0
    due = -1
    denied = 0
    previous = -4
    goal = initial
    active = 0
    total = dict.fromkeys(("done", "jumps", "bars", "faults", "gusts"), 0)
    for tick, r in enumerate(seq):
        require(r["tick"] == tick and r["order"] == orders.get(tick, 0), "schedule")
        require(
            (r["start"], r["end"], r["phase"], r["shift"], r["gain"])
            == (start, end, phase, shift, multiplier),
            "perturbations",
        )
        require((r["state"] == "Running") == (tick + 1 < len(seq)), "terminal tail")
        require((r["state"] == "Complete") == (r["done"] == 6), "gate count")
        require(r["state"] != "Timeout" or tick == 459, "timeout")
        require(r["goal"] == goal and r["fresh"] in (0, 1), "observation")
        if r["fresh"]:
            previous = tick
        require(tick - previous < 4, "stale camera")
        if r["order"]:
            active = r["order"]
            result["tokens"] += 1
        delta = {k: r[k] - v for k, v in total.items()}
        require(
            set(delta.values()) <= {0, 1} and delta["bars"] <= delta["done"], "physics"
        )
        if delta["done"] and r["state"] == "Running" and active in (1, 3):
            goal ^= 1
            result["switches"] += 1
            if active == 3:
                active = 0
        require(r["next"] == goal, "unexpected target")
        raw = r["raw"]
        require(0 <= raw <= 63 and abs(r["yaw"]) <= 14.0, "command")
        planned = raw
        new = bool(raw & 16 and tick >= hold and tick > due)
        if new:
            hold = tick + 12
            pred = method in ("Visual", "Time")
            if pred:
                require(
                    -64 <= r["eta"] <= 64 and 0 <= r["risk"] <= 1, "network outputs"
                )
                ask = max(0, min(8, floor(r["eta"] - APEX + 0.5)))
                allow = method == "Time" or r["risk"] >= cutoff
                want = ask if allow else 0
            else:
                want = {
                    "Raw": 0,
                    "Fixed": 2,
                    "Fixed3": 3,
                    "Echo": 6 if denied >= 3 else 0,
                }[method]
            require(r["wait"] == want, "unverified hold")
            result["requests"] += 1
            result["delayed"] += int(want != 0)
            result["wait_ticks"] += want
            due = tick + want
        else:
            require(r["wait"] == -1, "no new launch request")
        if not (new and method in ("Visual", "Time")):
            require((r["eta"], r["risk"]) == (-1.0, -1.0), "unexpected score")
        if tick < due:
            planned &= ~16
        elif tick == due:
            planned |= 16
        if start <= tick < end and (tick + phase) % 3 < loss:
            planned &= ~32
        require(planned == r["mask"], "unexpected key")
        blocked = bool(raw & 32 and not planned & 32)
        denied = denied + 1 if blocked else 0
        result["denied"] += int(blocked)
        if delta["jumps"]:
            require(planned & 16, "unrequested jump")
            result["forward_turn_launch"] += int(
                bool(planned & 1) and abs(r["yaw"]) >= 1
            )
        total = {k: r[k] for k in total}
        result["views"] += r["fresh"]
    result.update(total)
    state = seq[-1]["state"]
    result.update(
        {
            "runs": 1,
            "ticks": len(seq),
            "all_tokens": int(result["tokens"] == 4),
            "clean": int(state == "Complete" and total["faults"] == 0),
            "modified": int(result["delayed"] > 0),
            "contact_runs": int(total["faults"] > 0),
            state: 1,
        }
    )
    return result


def prefix(a, b, *, same_method=False):
    # Equal actuator history must produce the same actions and observations.
    for x, y in zip(a, b, strict=False):
        for f in ("tick", "goal", "fresh", "raw", "yaw"):
            require(x[f] == y[f], "unpaired model input")
        if same_method:
            for f in ("wait", "eta", "risk"):
                require(x[f] == y[f], "responded before intervention")
        if x["mask"] != y["mask"]:
            if same_method:
                require(x["mask"] ^ y["mask"] == 32, "actuator divergence")
            return
        for f in ("next", "done", "jumps", "bars", "faults", "gusts", "state"):
            require(x[f] == y[f], "unpaired trajectory")
    require(len(a) == len(b), "missing actions")


def gather(path, first, count, cutoff):
    order = product(range(first, first + count), (0, 1), (0, 2), (0, 1, 2, 3), METHODS)
    sample = {}
    unperturbed = {}
    for key, trace in groupby(
        rows(path), lambda r: tuple(r[k] for k in (*GROUP, "method"))
    ):
        require(key == next(order, None), "missing trial")
        seq = list(trace)
        if key[-1] == "Raw":
            base = seq
        else:
            prefix(base, seq)
        if key[3] == 0:
            unperturbed[key[-1]] = seq
        else:
            prefix(unperturbed[key[-1]], seq, same_method=True)
        sample[key] = assess(seq, cutoff)
    require(next(order, None) is None, "truncated trial list")
    return sample


def compare(sample, method):
    counts = Counter()
    route = Counter()
    size = Counter()
    for (seed, i, d, l, m), data in sample.items():
        if m != method:
            continue
        other = sample[seed, i, d, l, POLICY]
        counts[data["clean"], other["clean"]] += 1
        route[seed] += other["clean"] - data["clean"]
        size[seed] += 1
    require(len(set(size.values())) == 1, "imbalanced comparison")
    changes = np.array([v / size[k] for k, v in route.items()])
    dist = (
        np.random.default_rng(1185)
        .choice(changes, size=(10000, len(route)))
        .mean(axis=1)
    )
    return {
        "gain": counts[0, 1],
        "loss": counts[1, 0],
        "both": counts[1, 1],
        "neither": counts[0, 0],
        "delta_pp": round(float(changes.mean() * 100), 3),
        "bootstrap95_pp": np.round(np.quantile(dist, [0.025, 0.975]) * 100, 3).tolist(),
    }


def summarize(samples):
    result = {}
    for method in METHODS:
        stats = Counter()
        for k, r in samples.items():
            if k[-1] == method:
                stats.update(r)
        result[method] = dict(sorted(stats.items()))
        result[method]["clean_pct"] = round(100 * stats["clean"] / stats["runs"], 3)
        if method != POLICY:
            result[method]["time_vs_this"] = compare(samples, method)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("freeze", "dev", "test"))
    p.add_argument("--csv", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--run", type=Path)
    args = p.parse_args()
    stamp = signature()
    if args.part == "freeze":
        with LOCK.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(stamp, indent=2) + "\n")
        return
    if args.part == "test":
        require(stamp == json.loads(LOCK.read_bytes()), "model or assessment changed")
    if not args.csv or not args.output or args.output.exists():
        p.error("supply trial log and fresh output path")
    train = json.loads(TRAIN.read_bytes())
    require(train["sha256"] == digest(WEIGHTS), "unmatched weights")
    start, n = PARTS[args.part]
    limit = train["cutoff_pct"]
    if args.run:
        subprocess.run(
            [
                str(args.run.resolve()),
                str(WEIGHTS),
                str(limit),
                str(start),
                str(n),
                str(args.csv),
            ],
            check=True,
        )
    trials = gather(args.csv, start, n, limit / 100.0)
    report = {
        "platform": platform.system(),
        "split": args.part,
        "signature": hashlib.sha256(
            json.dumps(stamp, sort_keys=True).encode()
        ).hexdigest(),
        "trials_sha256": digest(args.csv),
        "runs": len(trials),
        "ticks": sum(t["ticks"] for t in trials.values()),
        "cutoff_pct": limit,
        "all": summarize(trials),
        "loss_per_three": {
            str(loss): summarize({k: r for k, r in trials.items() if k[3] == loss})
            for loss in range(4)
        },
        "lag_ms": {
            str(lag * 50): summarize({k: r for k, r in trials.items() if k[2] == lag})
            for lag in (0, 2)
        },
    }
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    for method, summary in report["all"].items():
        print(method, summary["clean"], summary["runs"], summary["clean_pct"])


if __name__ == "__main__":
    main()
