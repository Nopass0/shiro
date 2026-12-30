"""Correlate the timing tail with interpreter collections. No GC tuning."""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

from bench.one_rank import ROOT
from shira.one_value import OneValue


def run(root, out, rounds):
    model = OneValue(Path("models/one_value.npz"), Path("models/slot_words.tsv"))
    ref = json.loads(Path("reports/one_value.json").read_text())
    active = None
    event = None
    events = []
    samples = []

    def notify(stage, meta):
        nonlocal event
        if stage == "start":
            event = time.thread_time_ns()
        elif event is not None and active is not None:
            events.append(
                (active, meta.get("generation"), (time.thread_time_ns() - event) / 1e6)
            )
            event = None

    gc.callbacks.append(notify)
    try:
        for rep in range(rounds):
            for split, group in ref["sets"].items():
                for i, _, has_answer, _ in group["predictions"]:
                    with np.load(
                        root / split / f"{i:05d}.npz", allow_pickle=False
                    ) as f:
                        field = json.loads(str(f["stamp"]))[2]
                        x = list(f["scores"].astype("f").reshape(-1, 10, 35))
                        raw = str(f["raw"])
                    if not raw:
                        continue
                    tag = (rep, split, i)
                    active = tag
                    t = time.perf_counter_ns()
                    tc = time.thread_time_ns()
                    result = model.suggest(raw, [field], x)
                    cpu = (time.thread_time_ns() - tc) / 1e6
                    wall = (time.perf_counter_ns() - t) / 1e6
                    active = None
                    assert int(bool(result)) == has_answer
                    samples.append((tag, cpu, wall))
    finally:
        gc.callbacks.remove(notify)
    counts = {
        tag: sum(span for token, _, span in events if token == tag)
        for tag, _, _ in samples
    }
    metrics = {
        "rows": len(samples),
        "rounds": rounds,
        "in_call_collections": len(events),
        "worst_collections": sorted(events, key=lambda z: -z[-1])[:4],
        "worst_cpu_ms": [
            [tag, cpu, wall, counts[tag]]
            for tag, cpu, wall in sorted(samples, key=lambda z: -z[1])[:6]
        ],
        "worst_wall_ms": [
            [tag, cpu, wall, counts[tag]]
            for tag, cpu, wall in sorted(samples, key=lambda z: -z[2])[:6]
        ],
    }
    for k, series in (
        ("cpu", [s[1] for s in samples]),
        ("cpu_without_gc", [cpu - counts[tag] for tag, cpu, _ in samples]),
        ("wall", [s[2] for s in samples]),
    ):
        metrics[k] = np.percentile(series, [50, 95, 99, 100]).round(3).tolist()
    print(
        metrics["worst_cpu_ms"][0],
        metrics["worst_wall_ms"][0],
        metrics["cpu"],
        metrics["wall"],
    )
    out.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("reports/one_tail.json"))
    p.add_argument("--rounds", type=int, default=4)
    run(**vars(p.parse_args()))
