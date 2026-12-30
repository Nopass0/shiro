"""Held-out VPT calibration. Only pixels and past *rescaled* turns reach estimators."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from bench.gain_data import (
    MANIFESTS,
    PERIODS,
    ROOT,
    cached_dev,
    extract,
    fetch,
    frames,
    select,
)
from bench.gain_flow import (
    WEIGHTS,
    Estimator,
    geometry,
    integrate,
    read,
    reliability,
)
from scripts.vpt_stream import split

LOCK = ROOT / "reports/gain-flow-freeze.json"
CASES = ("unchanged", "half", "double", "switch")
FILES = [
    "bench/gain_data.py",
    "bench/gain_flow.py",
    "bench/gain_transfer.py",
    "bench/gain_replay.rs",
    "src/voxel/optical.rs",
    "src/voxel/render.rs",
    "scripts/vpt_stream.py",
    "shira/optim.py",
    "models/flow_gain.bin",
    *MANIFESTS,
]


def stamp():
    result = {}
    for name in FILES:
        data = (ROOT / name).read_bytes()
        if not name.endswith(".bin"):
            data = data.replace(b"\r\n", b"\n")
        result[name] = hashlib.sha256(data).hexdigest()
    return result


def schedule(yaw):
    # Rotation at index t affects the next RGB. Quarter boundaries are
    # aligned to the 4-tick schedule, not to the human's movements.
    gains = np.tile([1.0, 0.5, 2.0, 1.0], (len(yaw), 1))
    quarter = len(yaw) // 16 * 4
    gains[quarter : 2 * quarter, 3] = 0.5
    gains[2 * quarter : 3 * quarter, 3] = 2.0
    commands = (yaw[:, None] / gains).astype("<f4")
    return commands, gains


def optical(binary, path, work, commands, crop=False):
    log = work / ("crop.csv" if crop else "direct.csv")
    field = work / ("crop.f32" if crop else "direct.f32")
    commands.tofile(field)
    with subprocess.Popen(
        frames(path, 384, 216, crop), stdout=subprocess.PIPE
    ) as decode:
        assert decode.stdout
        with decode.stdout, log.open("xb") as out:
            subprocess.run(
                [str(binary.resolve()), str(field)],
                stdin=decode.stdout,
                stdout=out,
                check=True,
                timeout=500,
            )
        if decode.wait(timeout=60):
            raise RuntimeError("decoder")
    values = np.loadtxt(log, skiprows=1, delimiter=",")
    n = len(commands)
    if values.shape != (n * 12, 4) or not np.isfinite(values).all():
        raise ValueError("sensor output")
    table = values.reshape(n, 3, 4, 4)
    if not (
        np.all(table[:, :, :, 0] == np.arange(n)[:, None, None])
        and np.all(table[:, :, :, 1] == np.array(PERIODS)[None, :, None])
        and np.all(table[:, :, :, 2] == np.arange(4)[None, None, :])
        and np.all((table[:, :, :, 3] >= 0.43) & (table[:, :, :, 3] <= 2.5))
    ):
        raise ValueError("missing or unordered frames")
    return {p: table[:, i, :, 3] for i, p in enumerate(PERIODS)}


def replay(z, net, commands, p, kind):
    # The control stream is observed up to t-1 only. Never read labels here.
    x = z[:, 6]
    good = (abs(x) >= 2.5) & (abs(x) < 22.0)
    confidence = np.full(len(x), 0.85)
    if kind == "geometry":
        good &= (z[:, 1] < 1.5) & (z[:, 4] >= 12)
    else:
        confidence, correction = reliability(net, z)
        good &= confidence >= 0.73
        if kind == "learned":
            x = x * correction
        elif kind != "confidence":
            raise ValueError("unknown calibration")
    pred = np.ones((len(x) + 1, commands.shape[1]))
    for k, u in enumerate(commands.T):
        state = Estimator()
        turn = integrate(u, p)
        if len(turn) != len(x):
            raise ValueError("command count")
        for i, value in enumerate(turn):
            if good[i] and value * x[i] > 0:
                state.update(x[i] / value, confidence[i])
            pred[i + 1, k] = state.value()
    # Intervening decisions retain the most recent estimate unchanged.
    return np.repeat(pred, p, axis=0)[: len(commands)]


def assess(estimate, gains):
    if estimate.shape != gains.shape or not np.isfinite(estimate).all():
        raise ValueError("gain shape")
    result = {}
    for tag, s, g in zip(CASES, estimate.T, gains.T, strict=True):
        err = abs(s / g - 1)
        ok = err <= 0.15
        starts = np.flatnonzero(g[1:] != g[:-1]) + 1
        transitions = []
        for lo, hi in zip(
            starts, [*starts[1:], len(g)] if len(starts) else [], strict=True
        ):
            seq = ok[lo:hi]
            locations = np.flatnonzero(seq[:-2] & seq[1:-1] & seq[2:])
            transitions.append(int(locations[0]) * 50 if len(locations) else None)
        result[tag] = {
            "ticks": len(ok),
            "within15": int(ok.sum()),
            "mean_relative_error": round(float(err.mean()), 6),
            "median_relative_error": round(float(np.median(err)), 6),
            "over50": int((err > 0.5).sum()),
            "lock_ms": transitions,
        }
    return result


def score(binary, path, work, yaw):
    commands, gains = schedule(yaw)
    raw = optical(binary, path, work, commands)
    crop = optical(binary, path, work, commands, crop=True)
    parts = extract(path, len(yaw))
    weights = read(WEIGHTS.read_bytes())
    out = {}
    for p in PERIODS:
        v, cost = parts[p]
        z = geometry(v)
        methods = {
            "unadapted": np.ones_like(gains),
            "slalom": raw[p],
            "slalom_crop": crop[p],
        }
        for method in ("geometry", "confidence", "learned"):
            methods[method] = replay(z, weights, commands, p, method)
        out[f"{20 // p}hz"] = {
            "flow_ms_p50_p95_p99_max": np.round(
                np.percentile(cost, [50, 95, 99, 100]) * 1e-6, 6
            ).tolist(),
            "observations": len(v),
            "methods": {key: assess(s, gains) for key, s in methods.items()},
        }
    return out


def summarize(episodes):
    summary = {}
    for p in PERIODS:
        rate = f"{20 // p}hz"
        entries = [v[rate]["methods"] for v in episodes.values()]
        methods = {}
        for method in entries[0]:
            cases = {}
            for key in CASES:
                items = [v[method][key] for v in entries]
                n = sum(r["ticks"] for r in items)
                pooled = sum(r["within15"] for r in items)
                locks = [a for r in items for a in r["lock_ms"] if a is not None]
                cases[key] = {
                    "ticks": n,
                    "within15": pooled,
                    "accuracy_pct": round(100 * pooled / n, 3),
                    "over50": sum(r["over50"] for r in items),
                    "mean_relative_error": round(
                        sum(i["mean_relative_error"] * i["ticks"] for i in items) / n, 5
                    ),
                    "lock_count": len(locks),
                    "lock_ms_median": int(np.median(locks)) if locks else None,
                }
            methods[method] = cases
        summary[rate] = methods
    return summary


def save(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(data, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("freeze", "dev", "test"))
    ap.add_argument("--work", type=Path)
    ap.add_argument("--binary", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--dev", type=Path)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    frozen = stamp()
    if args.mode == "freeze":
        save(LOCK, frozen)
        return
    if args.mode == "test" and frozen != json.loads(LOCK.read_bytes()):
        ap.error("frozen comparison changed")
    if (
        not args.output
        or args.output.exists()
        or not args.work
        or not args.binary
        or not args.binary.is_file()
    ):
        ap.error("provide a compiled replay, a work directory and a new output file")
    if args.dev and args.mode != "dev":
        ap.error("dev cache only on dev")
    args.work.mkdir(parents=True, exist_ok=True)
    folds = split() if not args.dev else None
    episodes = {}
    for row in select()[args.mode]:
        name = row["episode"]
        print("starting", name, flush=True)
        with tempfile.TemporaryDirectory(dir=args.work) as folder:
            work = Path(folder)
            path, yaw = cached_dev(args.dev) if args.dev else fetch(row, work, folds)
            episodes[name] = score(args.binary, path, work, yaw)
        print("evaluated", name, len(yaw), flush=True)
    out = {
        "split": args.mode,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "stamp": hashlib.sha256(
            json.dumps(frozen, sort_keys=True).encode()
        ).hexdigest(),
        "totals": summarize(episodes),
        "episodes": episodes,
    }
    save(args.output, out)


if __name__ == "__main__":
    main()
