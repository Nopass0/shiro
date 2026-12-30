"""Evaluate final text routes after segmentation, including all no-hits.

Unlike the independent head metrics, this calls the real planner for each
turn without an attached desktop, microphone device or a GGUF. It does not
run operating system commands. Synthetic mistakes can produce an unwanted
proposed plan; those are counted separately.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench.help_context_fit import traces
from bench.help_voice_data import phrases
from shira.continuation import ChatPause
from shira.worker import Local


def stream(record):
    g = ChatPause()
    output = []
    for frame, event, idx, text, code in record["turns"]:
        output.extend(g.tick(frame))
        output.extend(
            g.route({"event": event, "id": idx, "text": text, "code": code}, frame)
        )
    output.extend(g.tick(9999))
    return [e for e in output if e["event"] == "heard"]


def one(app, items, metadata):
    result = []
    app.history.clear()
    app.actions.cancel()
    app.inputs = {"mic"}
    for turn in items:
        if turn["event"] != "heard":
            continue
        obj = {
            "cmd": "ask",
            "id": len(metadata) + 1,
            "text": turn["text"],
            "personal": False,
        }
        if "prior_clause" in turn:
            obj["prior_clause"] = turn["prior_clause"]
        metadata.clear()
        t0 = time.perf_counter()
        app.command(obj)
        ms = 1000 * (time.perf_counter() - t0)
        events = [e for e in metadata if "route" in e]
        if not events:
            result.append({"route": "unknown", "key": "", "ms": round(ms, 3)})
            continue
        out = events[-1]
        key = out.get("evidence", "") if out.get("source") == "guide" else ""
        result.append(
            {
                "route": out.get("route", ""),
                "key": key.removeprefix("help."),
                "ms": round(ms, 3),
                "context": bool(out.get("context_help")),
                "joined": bool(out.get("joined_speech")),
            }
        )
    return result


def run(args):
    report = {}
    with TemporaryDirectory() as td:
        emitted = []
        root = Path(td)
        app = Local(
            args.base, args.models, root / "none", root / "state", emitted.append
        )
        try:
            for speaker in ("text", "dmitri", "denis", "natasha"):
                cases = (
                    [
                        (key, [{"event": "heard", "text": q}])
                        for key, q in phrases(args.split)
                    ]
                    if speaker == "text"
                    else [
                        (r["key"], stream(r))
                        for r in traces(args.data, args.split, speaker)
                    ]
                )
                counts = Counter()
                times = []
                bad = []
                for i, (expected, events) in enumerate(cases):
                    response = one(app, events, emitted)
                    if args.verbose:
                        for event, reply in zip(events, response, strict=True):
                            if reply["route"] not in ("chat", "voice"):
                                print(
                                    "route", speaker, i, reply["route"], event["text"]
                                )
                    keys = [r["key"] for r in response if r["key"]]
                    times.extend(r["ms"] for r in response)
                    counts["items"] += 1
                    counts["known" if expected else "other"] += 1
                    counts["turns"] += len(response)
                    counts["multi"] += len(response) > 1
                    counts["empty"] += not bool(response)
                    counts["context"] += sum(r.get("context", False) for r in response)
                    counts["joined"] += sum(r.get("joined", False) for r in response)
                    counts["proposals"] += sum(
                        r["route"] in {"action", "board", "needle"} for r in response
                    )
                    for r in response:
                        counts["route_" + r["route"]] += 1
                    if keys:
                        name = (
                            "false"
                            if not expected
                            else "wrong"
                            if keys != [expected]
                            else "correct"
                            if len(response) == 1
                            else "after_extra_turn"
                        )
                        counts[name] += 1
                        if name in ("false", "wrong"):
                            bad.append({"index": i, "keys": keys, "expected": expected})
                    elif expected:
                        counts["missed"] += 1
                report[speaker] = {
                    "counts": dict(counts),
                    "errors": bad,
                    "p50_p95_ms": np.round(np.percentile(times, [50, 95]), 3).tolist(),
                }
                print(speaker, counts, flush=True)
        finally:
            app.close()
    args.output.write_text(json.dumps(report, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--data", type=Path, default=Path("runs/help"))
    p.add_argument("--split", choices=("blind", "longtest"), default="longtest")
    p.add_argument("--verbose", action="store_true")
    run(p.parse_args())
