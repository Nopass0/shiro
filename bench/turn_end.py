"""Measure speculative endpoint probes. Never emit commands, audio or transcriptions."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bench.brake_memory import samples
from bench.brake_stream import cases
from bench.duplex import onset
from bench.preview_rows import PACKET
from shira.duplex import Decoder, Front
from shira.hearing import Listener
from shira.turn_end import Offset, isolated


def corpus(args):
    bad = set()
    if args.split == "dev":
        bad = set(
            json.loads(Path("reports/brake-memory-dev.json").read_text())["excluded"]
        )
    for i, item in enumerate(cases(args)):
        if i not in bad:
            yield item
    if args.calls:
        for who in ["natasha", "dmitri"] if args.split == "dev" else ["denis"]:
            for r, x in samples(args.calls / who / "call"):
                label = "call" if r["label"] else "hard"
                yield (
                    label,
                    bool(r["label"]),
                    5120 + onset(x),
                    np.pad(x, (5120, 8192 + (-len(x)) % PACKET)),
                    None,
                )


def timings(target):
    return (
        target.strong >= 2,
        target.weak >= 2 and target.slope >= 2,
        target.low >= 1,
        target.low >= 2,
        target.strong >= 3 and target.low >= 1,
        target.weak >= 3 or target.low >= 2,
    )


def captures(args):
    rows = []
    out = []
    t = time.perf_counter()

    def observe(e):
        if e["event"] == "stop":
            out.append(tick)

    net = Listener(args.base, 1, with_events=False)
    decoder = Decoder(net, observe)
    front = Front(args.base, args.models, observe, decoder.consume, lambda *_: None)
    front.preview = front.gain = None
    for i, (kind, yes, first, mic, ref) in enumerate(corpus(args)):
        if args.targets_only and not yes:
            continue
        if i % args.stride != args.position:
            continue
        front.cancel()
        out.clear()
        tick = 0.0
        probe = Offset()
        done = set()
        attempts = []
        for off in range(0, len(mic), PACKET):
            end = off + PACKET
            tick = (end - first) / 16
            was = front.active
            front.packet(
                mic[off:end],
                None if ref is None else ref[off:end],
                playing=ref is not None,
            )
            if not front.active:
                if was:
                    probe.reset()
                    done.clear()
                continue
            if not was:
                # The front buffer holds at most 14 packets in the current
                # segment. Only 3 were required for start-of-speech.
                for x in list(front.ring["mic"])[-4:-1]:
                    probe.packet(x, 1.0)
            ratio = probe.packet(front.ring["mic"][-1], front.last_prob)
            if (
                out
                or front.echo_ttl
                or front.trigger
                or not 6 <= front.duration <= 15
                or net.frames not in (2, 3)
            ):
                continue
            variants = timings(probe)
            due = [j for j, ready in enumerate(variants) if j not in done and ready]
            if not due:
                continue
            done.update(due)
            clock = time.process_time_ns()
            result = isolated(net, front.wave, 2)
            cost = (time.process_time_ns() - clock) / 1e6
            attempts.append(
                {
                    "on": due,
                    "t": round(tick, 2),
                    "blocks": net.frames,
                    "tail": len(front.wave),
                    "ratio": round(ratio, 5),
                    "p": round(front.last_prob, 4),
                    "ms": round(cost, 3),
                    "votes": [
                        [bool(q), round(u, 6), round(v, 6)] for q, u, v in result
                    ],
                }
            )
        if front.active:
            front.end()
        rows.append(
            {
                "i": i,
                "group": kind,
                "target": yes,
                "base": min(out) if out else None,
                "probes": attempts,
            }
        )
        if (i // args.stride) % 30 == 0:
            print(i, round(time.perf_counter() - t, 2), len(attempts), flush=True)
            args.out.write_text(json.dumps(rows, indent=1) + "\n")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path("runs/phrases/winbase"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--calls", type=Path)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--targets-only", action="store_true")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--position", type=int, default=0)
    p.set_defaults(golos=None)
    a = p.parse_args()
    if not 0 <= a.position < a.stride:
        raise ValueError("bad stride")
    records = captures(a)
    a.out.write_text(json.dumps(records, indent=1) + "\n")
    print("done", len(records), sum(bool(r["probes"]) for r in records), flush=True)
