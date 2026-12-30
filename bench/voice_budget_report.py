"""Validate and summarize an unmodified single-processor speech lab trace."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from bench.voice_budget import HZ, ROWS, budget
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import acoustic_blocks

FRAMES = ("short", "buffered", "constrained")


def trace(row, key):
    for field in ("first_sha256", "sha256"):
        if not re.fullmatch(r"[a-f0-9]{64}", row[field]):
            raise ValueError("absent PCM fingerprint")
    if (
        row["key"] != key
        or not row["samples"]
        or not all(type(n) is int and n > 0 for n in row["samples"])
    ):
        raise ValueError("unmatched acoustic output")
    for clock in ("wall", "cpu"):
        elapsed = [*row[clock], row[clock + "_end"]]
        if (
            len(elapsed) != len(row["samples"]) + 1
            or not all(math.isfinite(t) and t >= 0 for t in elapsed)
            or elapsed != sorted(elapsed)
        ):
            raise ValueError("invalid block clock")


def audit(data):
    n, reps = data["prompts"], data["repeat"]
    if not 1 <= n <= len(ROWS) or not 1 <= reps <= 32:
        raise ValueError("unexpected speech workload")
    rows = ROWS[:n]
    signature = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    if data["source"] != SOURCE or data["prompt_sha256"] != signature:
        raise ValueError("unexpected graph or speech inputs")
    if data["threads"] != 1 or data["logical_cpu_limit"] != 1:
        raise ValueError("single-thread, single-processor trace required")
    if not math.isfinite(data["load_ms"]) or data["load_ms"] < 0:
        raise ValueError("invalid load time")
    trace(data["cold"], ROWS[5][0])
    expected = Counter({k: reps for k, _, _ in rows})
    old = None
    table = {}
    if set(data["results"]) != set(FRAMES):
        raise ValueError("missing block size")
    hashes = {k: set() for k, _, _ in rows}
    for mode in FRAMES:
        result = data["results"][mode]
        first = acoustic_blocks(
            mode != "constrained",
            0.116 if mode == "buffered" else 0.0,
            data["slow_graph"],
        )[0]
        if result["initial_frames"] != first or result["cancel_replay_passed"] != min(
            4, n
        ):
            raise ValueError("unexpected startup or cancellation checks")
        records = result["rows"]
        order = [r["key"] for r in records]
        if Counter(order) != expected or (old is not None and order != old):
            raise ValueError("unpaired prompts")
        old = order
        mode_hashes = {k: set() for k in expected}
        duration = []
        for row in records:
            trace(row, row["key"])
            key = row["key"]
            hashes[key].add(row["sha256"])
            mode_hashes[key].add(row["sha256"])
            duration.append(sum(row["samples"]))
        replay = {
            "cpu": budget(records, "cpu", 1.0),
            "wall": budget(records, "wall", 1.0),
            "hypothetical_cpu": [budget(records, "cpu", x) for x in (2, 3, 4, 6)],
        }
        if any(result[k] != v for k, v in replay.items()):
            raise ValueError("inconsistent deadline summary")
        table[mode] = {
            "initial_frames": first,
            "turns": len(records),
            "seconds": round(sum(duration) / HZ, 4),
            "cancel_replay_passed": result["cancel_replay_passed"],
            "within_mode_identical": sum(len(s) == 1 for s in mode_hashes.values())
            if reps > 1
            else None,
            "peak_first_wall_ms": round(max(r["wall"][0] for r in records), 3),
            **replay,
        }
    return {
        "version": 1,
        **{
            k: data[k]
            for k in (
                "source",
                "platform",
                "logical_cpu_limit",
                "threads",
                "native_vector",
                "slow_graph",
                "repeat",
                "prompts",
                "prompt_sha256",
            )
        },
        "load_wall_ms": round(data["load_ms"], 3),
        "cold_first_wall_ms": round(data["cold"]["wall"][0], 3),
        "across_modes_identical": sum(len(s) == 1 for s in hashes.values()),
        "results": table,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--commit")
    p.add_argument("--run", type=int)
    p.add_argument("--job", type=int)
    p.add_argument("--artifact", type=int)
    p.add_argument("--zip-sha256")
    args = p.parse_args()
    raw = args.input.read_bytes()
    report = audit(json.loads(raw))
    report["trace_sha256"] = hashlib.sha256(raw).hexdigest()
    ids = {
        k: getattr(args, k) for k in ("commit", "run", "job", "artifact", "zip_sha256")
    }
    if any(v is not None for v in ids.values()):
        if (
            not re.fullmatch(r"[a-f0-9]{40}", args.commit or "")
            or not re.fullmatch(r"[a-f0-9]{64}", args.zip_sha256 or "")
            or not all(ids[k] and ids[k] > 0 for k in ("run", "job", "artifact"))
        ):
            raise ValueError("incomplete external archive provenance")
        report["provenance"] = ids
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
