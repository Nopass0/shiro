"""Check simulator logs and compare the exported Rust policy with PyTorch."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def rows(root):
    with root.with_suffix(".episodes.csv").open() as f:
        records = list(csv.DictReader(f))
    counts = np.array([int(d["ticks"]) for d in records])
    if not records or (counts < 1).any():
        raise ValueError("truncated episode log")
    with root.with_suffix(".csv").open() as f:
        data = np.loadtxt(f, delimiter=",", skiprows=1, ndmin=2)
    if len(data) != counts.sum() or not np.isfinite(data).all():
        raise ValueError("inconsistent motion log")
    index = np.repeat(np.arange(len(records)), counts)
    if not np.array_equal(data[:, 0], index) or not np.array_equal(
        data[:, 1], np.arange(len(index)) - np.repeat(counts.cumsum() - counts, counts)
    ):
        raise ValueError("out-of-order frame")
    return records, data


def measures(a):
    return {
        k: round(float(v) * 1.0e-6, 5)
        for k, v in zip(
            ["p50_ms", "p95_ms", "p99_ms", "max_ms"],
            np.percentile(a, [50, 95, 99, 100]),
        )
    } | {"over_50_ms": int((a > 50_000_000).sum())}


def evaluate(root: Path):
    records, x = rows(root)

    def total(k):
        return sum(int(d[k]) for d in records)

    seeds = {int(d["seed"]) for d in records}
    if len({(d["seed"], d["goal"]) for d in records}) != len(records):
        raise ValueError("repeated episode")
    clean = Counter(
        int(d["seed"])
        for d in records
        if d["status"] == "Complete"
        and all(d[k] == "0" for k in ("faults", "extra"))
        and d["jumps"] == "3"
        and d["bars"] == "3"
    )
    masks = x[:, 3].astype(np.int32)
    run = (masks & 1) == 1
    turn = np.abs(x[:, 4]) >= 0.75
    more = (masks & 16) != 0
    triple = run & turn & more
    rising = triple & ((x[:, 1] == 0) | ~np.roll(more, 1))
    return {
        "seeds": [min(seeds), max(seeds)],
        "episodes": len(records),
        "complete": sum(d["status"] == "Complete" for d in records),
        "clean": sum(clean.values()),
        "both_clean": sum(v == 2 for v in clean.values()),
        "outcomes": dict(Counter(d["status"] for d in records)),
        **{
            k: total(k)
            for k in ("ticks", "gates", "jumps", "bars", "faults", "extra", "knocks")
        },
        "turn_and_w_frames": int((run & turn).sum()),
        "triple_frames": int(triple.sum()),
        "triple_onsets": int(rising.sum()),
        "timing": {
            k: measures(x[:, j])
            for k, j in (("decide", 18), ("render", 17), ("total", 19))
        },
        "misses": [
            [int(r["seed"]), int(r["goal"]), int(r["gates"]), r["status"]]
            for r in records
            if r["status"] != "Complete"
        ][:5],
    }


def parity(folder, delay=0):
    import torch

    from .train_slalom import GOALS, OBS, Reflex, inference

    torch.set_num_threads(1)
    net = Reflex()
    with np.load(folder / "adapter.npz", allow_pickle=False) as f:
        net.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    r, data = rows(folder / "export")
    raw = np.fromfile(folder / "export.float", "<f4").reshape(len(data), OBS + GOALS)
    outputs = []
    i = 0
    with torch.inference_mode():
        for episode in r:
            n = int(episode["ticks"])
            y, _ = net(torch.from_numpy(raw[None, i : i + n, :OBS]))
            outputs.append(y[0].numpy())
            i += n
    y = np.concatenate(outputs)
    pred = inference(y)
    bit = np.array([1, 32, 8, 4, 16])
    keys = (
        np.column_stack(
            (
                pred[:, 0] > 0,
                (pred[:, 1] * pred[:, 0]) > 0,
                pred[:, 2] > 0,
                pred[:, 2] < 0,
                pred[:, 3] > 0,
            )
        )
        @ bit
    )
    delta = float(np.max(np.abs(y - raw[:, OBS:])))
    if delay:
        if delay not in (1, 2):
            raise ValueError("unsupported command delay")
        start = 0
        for episode in r:
            end = start + int(episode["ticks"])
            shifted = min(end, start + delay)
            pred[shifted:end] = pred[start : end - (shifted - start)].copy()
            keys[shifted:end] = keys[start : end - (shifted - start)].copy()
            keys[start:shifted] = 0
            pred[start:shifted] = 0
            start = end
    angle = float(np.max(np.abs(pred[:, 4:6] - data[:, 4:6])))
    wrong = int(np.sum(keys != data[:, 3]))
    if delta > 0.0001 or angle > 0.001 or wrong:
        raise ValueError(f"runtime divergence {delta} {angle} {wrong}")
    return {
        "episodes": len(r),
        "frames": i,
        "logits": int(y.size),
        "max_abs_delta": delta,
        "max_angle_degrees": angle,
        "key_differences": wrong,
    }


def training(folder):
    doc = json.loads((folder / "report.json").read_text())
    if (
        doc["binary"]
        != hashlib.sha256((folder / "adapter.bin").read_bytes()).hexdigest()
    ):
        raise ValueError("export hash mismatch")
    hist = doc.pop("history")
    doc.update(at_start=hist[0], selected=hist[doc["best"]])
    return doc


def summarize(folder):
    variants = ("first", "eye", "second", "second-eye")
    trials = ["base", "teach-gust", "second/flip", "second/held", "second/two"]
    trials.extend(f"{k}/{trial}" for k in variants for trial in ("trial", "gust"))
    trials.extend(
        f"{k}/{trial}" for k in variants[2:] for trial in ("robust", "unseen")
    )
    return {
        "platform": "Linux x86-64, EPYC 9V74, single simulation thread, shared CPU",
        "hz": 20,
        "training": {k: training(folder / k) for k in variants},
        "replay": {name: evaluate(folder / name) for name in trials},
        "export": parity(folder / "second"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="Root of study or log prefix with --single")
    p.add_argument("--single", action="store_true")
    args = p.parse_args()
    print(json.dumps((evaluate if args.single else summarize)(args.path), indent=2))
