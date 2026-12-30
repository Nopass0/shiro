"""Rehearsal-only telemetry from pinned VPT episodes.

A separate, optional support flag is a sensitivity check for the physical
jump guard. It is never consumed by a learner or policy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_pulse_cache as cache

BOUND = 170 * (1 << 20)


def support(raw: bytes, count: int):
    altitude = np.asarray([json.loads(line)["pose"]["y"] for line in raw.splitlines()])
    if len(altitude) != count or not np.isfinite(altitude).all():
        raise ValueError("Unusable altitude annotation")
    rows = altitude[: count // cache.TICKS * cache.TICKS].reshape(-1, cache.TICKS)
    # Every window is an independently armed simulated trial. The executor
    # requires support to arm. Last tick's altitude is unknown at the first step.
    return np.abs(np.diff(rows, axis=1, prepend=rows[:, :1])) <= 1.0e-5


def space(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def fetch(row, folds, classes, root):
    path = cache.path(root, row["episode"])
    if path.is_file():
        return load(root, row)
    meta, raw = cache.scan(row["group"], row["shard"], folds, row["offset"])
    if any(row[k] != v for k, v in meta.items()):
        raise ValueError("Unpinned recording")
    if meta["bytes"] > 90_000_000 or space(root) + meta["bytes"] > BOUND:
        raise ValueError("Storage cap")
    with TemporaryDirectory(dir=root) as d:
        source = Path(d) / "one.mp4"
        cache.video(row, source)
        result = cache.pipe(source, cache.jvm(classes, "PulseReplay", row["count"]))
    nr = row["count"] // cache.TICKS
    z = np.frombuffer(result, dtype=cache.DTYPE).reshape(nr, 5, cache.TICKS)
    cache.check(z)
    y, check = cache.actions(raw)
    if len(y) != row["count"] or check != row["axis_agreement"]:
        raise ValueError("Action alignment")
    truth = y[: nr * cache.TICKS].reshape(nr, cache.TICKS, 11)
    stable = support(raw, row["count"])
    if space(root) + z.nbytes + truth.nbytes + stable.nbytes + 8192 > BOUND:
        raise ValueError("Telemetry cache limit")
    with TemporaryDirectory(dir=root) as d:
        target = Path(d) / path.name
        with target.open("xb") as f:
            np.savez_compressed(
                f,
                z=z,
                truth=truth,
                sha_y=cache.sha(truth.tobytes()),
                trace=cache.sha(result),
                meta=row["sha256"],
                labels=row["actions_sha256"],
                version=cache.TIMING,
                support=stable,
                sha_stable=cache.sha(stable.tobytes()),
            )
        target.rename(path)
    return load(root, row)


def load(root, row):
    z, y = cache.load(root, row)
    with np.load(cache.path(root, row["episode"]), allow_pickle=False) as f:
        ground = f["support"]
        if (
            ground.dtype != bool
            or ground.shape != y.shape[:2]
            or str(f["sha_stable"]) != cache.sha(ground.tobytes())
            or not ground[:, 0].all()
        ):
            raise ValueError("Bad sensitivity probe")
        return z, y, ground


def collect(root):
    if cache.sha(cache.MOD.read_bytes()) != cache.TIMING:
        raise ValueError("Wrong controller")
    root.mkdir(exist_ok=True, parents=True)
    folds = cache.split()
    rows = cache.known("train") + cache.known("dev")
    ordered = sorted(rows, key=lambda r: -r["bytes"])
    with TemporaryDirectory(dir=root) as d:
        classes = Path(d)
        cache.compile_sources([cache.JAVA], classes, [cache.MOD])
        for i, row in enumerate(ordered, 1):
            print(i, row["episode"], row["bytes"], space(root), flush=True)
            fetch(row, folds, classes, root)
    print("cache bytes", space(root), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    collect(p.parse_args().cache)
