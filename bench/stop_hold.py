"""Test a fixed two-packet continuation window after the first short-word hypothesis."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.brake_memory import samples
from bench.duplex import onset
from bench.preview_rows import PACKET
from bench.stop_continuation import cases
from bench.turn_end_score import score
from shira.duplex import Decoder, Front
from shira.hearing import Listener
from shira.turn_end import Offset, isolated

CFG = {"rule": 5, "mode": "one", "last": 0.82, "floor": 0.0}


def recheck(folder):
    for where in ("synthetic/test", "ref/denis/call"):
        for row, x in samples(folder / where):
            kind = (
                ("stop" if row["label"] else "background")
                if where.startswith("synthetic")
                else ("call" if row["label"] else "distractor")
            )
            yield (
                kind,
                bool(row["label"]),
                5120 + onset(x),
                np.pad(x, (5120, 8192 + (-len(x)) % 512)),
                None,
            )


def replay(front, net, row, flags):
    kind, target, first, pcm, ref = row
    front.cancel()
    flags.clear()
    hint = Offset()
    original = None
    trial = []
    earlier = None
    first_hit = None
    trace = []
    for pos in range(0, len(pcm), PACKET):
        stop = pos + PACKET
        tick = (stop - first) / 16
        previous = front.active
        front.packet(
            pcm[pos:stop],
            None if ref is None else ref[pos:stop],
            playing=ref is not None,
        )
        if flags and first_hit is None:
            first_hit = tick
        if not front.active or flags or front.trigger:
            original = None
            continue
        if not previous:
            hint.reset()
            original = None
            for x in list(front.ring["mic"])[-4:-1]:
                hint.packet(x, 1.0)
        ratio = hint.packet(front.ring["mic"][-1], front.last_prob)
        if not 6 <= front.duration <= 17 or net.frames not in (2, 3):
            continue
        if original is None:
            if (
                front.echo_ttl
                or front.duration > 15
                or (hint.weak < 3 and hint.low < 2)
            ):
                continue
            original = front.duration
            earlier = None
        elapsed = front.duration - original
        if elapsed > 2:
            continue
        trace.append((round(ratio, 5), round(front.last_prob, 4)))
        if elapsed not in (0, 2):
            continue
        if elapsed and (hint.weak < 2 and hint.low < 2):
            continue
        if elapsed and earlier is not None and net.frames == earlier[0]:
            trial.append(
                {
                    "t": tick,
                    "on": [7]
                    + ([] if front.echo_ttl else [8])
                    + ([9] if hint.weak >= 2 and front.last_prob < 0.40 else []),
                    "votes": earlier[1],
                    "ms": 0,
                }
            )
        if elapsed and front.echo_ttl:
            continue
        word, last, minimum = isolated(net, front.wave)[0]
        trial.append(
            {
                "t": tick,
                "on": [5 + elapsed // 2],
                "votes": [
                    [bool(word), round(last, 6), round(minimum, 6)],
                    [False, 0.0, 0.0],
                ],
                "ms": 0,
            }
        )
        if not elapsed:
            earlier = (net.frames, trial[-1]["votes"])
    if front.active:
        front.end()
    if flags and first_hit is None:
        first_hit = tick
    return {
        "target": target,
        "group": kind,
        "base": first_hit,
        "probes": trial,
        "trace": trace,
    }


def results(rows):
    phase = max((max(p["on"]) for r in rows for p in r["probes"]), default=0)

    def both(items):
        out = {}
        for k in range(5, phase + 1):
            a = score(items, dict(CFG, rule=k))
            a.pop("profile_two_median")
            out[
                {
                    5: "early",
                    6: "continued",
                    7: "retained",
                    8: "strict",
                    9: "retained_vad",
                }[k]
            ] = a
        return out

    return {
        "n": len(rows),
        "all": both(rows),
        "group": {
            k: both([r for r in rows if r["group"] == k])
            for k in sorted({r["group"] for r in rows})
        },
    }


def run(args):
    flags = []

    def event(msg):
        if msg["event"] == "stop":
            flags.append(True)

    net = Listener(args.base, 1, with_events=False)
    decoder = Decoder(net, event)
    front = Front(args.base, args.models, event, decoder.consume, lambda *_: None)
    front.preview = front.gain = None
    if args.source == "suffix":
        from bench.stop_suffix import clips

        corpus = clips(args.root)
    elif args.source == "vits":
        corpus = cases(args.root / "vits")
    elif args.source == "all":
        from bench.turn_end import corpus as all_rows

        args.calls = args.root / "ref"
        args.root = args.root / "synthetic"
        corpus = all_rows(args)
    else:
        corpus = recheck(args.root)
    saved = []
    for i, item in enumerate(corpus):
        if i % args.stride != args.position:
            continue
        r = replay(front, net, item, flags)
        saved.append(dict(i=i, **r))
        if len(saved) % 40 == 0:
            print(i, r["group"], flush=True)
    args.out.write_text(json.dumps(saved) + "\n")
    print(len(saved), results(saved)["all"], flush=True)


def join(args):
    rows = sorted(
        (r for name in args.files for r in json.loads(name.read_text())),
        key=lambda r: r["i"],
    )
    if [r["i"] for r in rows] != list(
        range({"all": 1577, "vits": 496, "suffix": 248, "recheck": 191}[args.source])
    ):
        raise ValueError("missing or duplicate trials")
    report = results(rows)
    report.update(source=args.source)
    if args.source == "suffix":
        report["sha256"] = hashlib.sha256(
            (args.root / "index.json").read_bytes()
        ).hexdigest()
    if args.source == "vits":
        report.update(
            hashes=[
                hashlib.sha256(
                    (args.root / f"vits/vits{sid}/index.json").read_bytes()
                ).hexdigest()
                for sid in (0, 1)
            ]
        )
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--source", choices=("vits", "all", "recheck", "suffix"), default="vits"
    )
    p.add_argument("--base", type=Path, default=Path("runs/phrases/winbase"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--files", nargs="+", type=Path)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--position", type=int, default=0)
    p.set_defaults(golos=None, split="test", synthetic=False)
    a = p.parse_args()
    if not 0 <= a.position < a.stride:
        raise ValueError("bad stride")
    if a.files:
        join(a)
    else:
        run(a)
