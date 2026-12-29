"""Replay IPC arrival times with a causal reserve against the same PCM schedule."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from shira.playout import MAX_HOLD_MS


def measure(row, guard):
    """Source-sample clock, exact arrival times, no audio device jitter."""
    hz = row["rate"]
    chunks = row["samples"]
    stamps = row["ms"]
    hint = row["hint_ms"] if guard else 0
    if (
        hz not in (16_000, 24_000)
        or len(stamps) != len(chunks)
        or not stamps
        or not 0 <= hint <= MAX_HOLD_MS
        or row["finished_ms"] < stamps[-1]
        or any(s <= 0 for s in chunks)
        or not all(math.isfinite(t) and t >= 0 for t in stamps)
        or sorted(stamps) != stamps
    ):
        raise ValueError("invalid callback trace")
    start = min(stamps[0] + hint, row["finished_ms"])
    end = start + chunks[0] * 1000 / hz
    total = 0.0
    gaps = 0
    for t, samples in zip(stamps[1:], chunks[1:], strict=True):
        # While in the initial reserve, packet two consumes that reserve
        # by exactly the duration it contributes. Otherwise continue normally.
        if t < start:
            old = start
            start = max(t, start - samples * 1000 / hz)
            end -= old - start
        if end < t:
            gap = t - end
            total += gap
            gaps += int(gap > 1.0)
            end = t
        end += samples * 1000 / hz
    return {
        "start_ms": round(start, 3),
        "gaps": gaps,
        "deficit_ms": round(total, 3),
        "cost_ms": round(start - stamps[0], 3),
    }


def describe(rows):
    def q(xs, frac):
        return sorted(xs)[math.ceil(frac * len(xs)) - 1]

    return {
        "count": len(rows),
        "first_ms_p50": q([r["start_ms"] for r in rows], 0.5),
        "first_ms_p95": q([r["start_ms"] for r in rows], 0.95),
        "turns_with_gaps": sum(r["gaps"] > 0 for r in rows),
        "gaps_over_1ms": sum(r["gaps"] for r in rows),
        "total_deficit_ms": round(sum(r["deficit_ms"] for r in rows), 3),
        "mean_cost_ms": round(sum(r["cost_ms"] for r in rows) / len(rows), 3),
    }


def compare(report):
    rows = report["rows"]
    if len(rows) < 2:
        raise ValueError("need a first utterance and a warm utterance")
    raw = [measure(r, False) for r in rows]
    guarded = [measure(r, True) for r in rows]
    for x, y, z in zip(raw, guarded, rows, strict=True):
        if (
            abs(x["deficit_ms"] - z["min_buffer_ms"]) > 0.0011
            or y["deficit_ms"] > x["deficit_ms"] + 0.0011
        ):
            raise ValueError("invalid timing result")
    return {
        "voice": report["identity"],
        "load_ms": report["load_ms"],
        "cancelled": report["cancelled"],
        "raw": describe(raw),
        "guarded": describe(guarded),
        "warm_raw": describe(raw[1:]),
        "warm_guarded": describe(guarded[1:]),
        "warm_rtf": report["warm"]["rtf"],
        "details": [{**r, "guarded": g} for r, g in zip(rows, guarded, strict=True)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    results = [compare(json.loads(src.read_text())) for src in args.input]
    for result in results:
        print(
            json.dumps(
                {
                    k: v
                    for k, v in result.items()
                    if k in ("raw", "guarded", "cancelled")
                }
            )
        )
    if args.out:
        args.out.write_text(json.dumps(results, indent=2) + "\n")
