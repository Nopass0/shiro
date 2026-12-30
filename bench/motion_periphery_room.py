"""Closed loop on a moving camera, separate from prerecorded gameplay."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from bench.motion_glance import timing
from bench.personal_timing_report import dump
from integrations.motion.periphery import stage
from integrations.motion.periphery.sensor import Sensor
from scripts import motion_periphery_zip as release
from scripts.motion_fresh import sha

PLAN = release.held.TRAINING / "motion-optics-room-freeze.json"
TEST = release.held.TRAINING / "motion-optics-room.json"
METHODS = ("off", "pd", "smooth", "measure", "fused")
START = 7_203_938
COUNT = 24
STEPS = 140
SWAP = (36, 78, 110)
BAD = (19, 65, 99)
MISSING = (23, 72)
STOP = 135


def protocol():
    hashes = {
        q.name: sha(q.read_bytes())
        for q in (
            Path(__file__),
            Path(stage.__file__),
            release.ROOT / "sensor.py",
            Path(release.__file__),
            release.held.FROZEN,
        )
    }
    return {
        "start": START,
        "count": COUNT,
        "steps": STEPS,
        "methods": list(METHODS),
        "gains": [0.78, 1.0, 1.24],
        "swaps": list(SWAP),
        "hidden": list(BAD),
        "duplicate": list(MISSING),
        "stop": STOP,
        "weights": {n: sha(b) for n, b in release.models().items()},
        "runtime": sha(release.runtime()),
        "sources": hashes,
        "conditions": "No action when occluded, on ordered stop or duplicate. Fused and simple PD tested separately on a shifted palette and field of view. Comparator and camera are confined to the room. World 20 Hz.",
    }


def play(scene, sensor, method, gain):
    ex = stage.Pursuit(scene, sensor, method, sensitivity=gain)
    rows = []
    for i in range(STEPS):
        if i in SWAP:
            ex.select(1 - ex.goal)
        if i == STOP:
            ex.stop()
        start = perf_counter_ns()
        ex.tick(ex.goal if i in BAD else -1, ex.goal if i in MISSING else -1)
        ns = perf_counter_ns() - start
        e = ex.error
        point = ex.visible
        hit = point is not None
        distance = abs(math.hypot(*point) - e) if hit else 0.0
        rows.append(
            (e, math.hypot(*ex.velocity), math.hypot(*ex.command), hit, distance, ns)
        )
    return np.array(rows)


def summary(allrows):
    a = np.array(allrows)
    frame = np.arange(STEPS)
    observed = (frame < STOP) & ~np.isin(frame, BAD + MISSING)
    targets = a[:, observed, 0]
    hits = targets < 2
    first = []
    for start in (0, *SWAP):
        inside = (a[:, start : start + 16, 0] < 2) & (a[:, start : start + 16, 3] == 1)
        consecutive = inside[:, :-1] & inside[:, 1:]
        first.extend(
            np.where(
                np.any(consecutive, axis=1), np.argmax(consecutive, axis=1), 16
            ).tolist()
        )
    acquired = [v for v in first if v < 16]
    errors = a[:, :, 0]
    eligible = (a[:, :, 3] > 0) & observed[None]
    return {
        "steps": int(targets.size),
        "tracked": int(eligible.sum()),
        "max_mask_error": round(float(a[:, :, 4][eligible].max()), 6)
        if eligible.any()
        else None,
        "mean_error": round(float(targets.mean()), 6),
        "median_error": round(float(np.median(targets)), 6),
        "p95_error": round(float(np.percentile(targets, 95)), 6),
        "inside_2": int(hits.sum()),
        "inside_active": int((hits & eligible[:, observed]).sum()),
        "mean_speed": round(float(a[:, observed, 1].mean()), 6),
        "stopped_commands": int((a[:, STOP:, 2] > 0).sum()),
        "bad_commands": int((a[:, BAD, 2] > 0).sum()),
        "duplicate_commands": int((a[:, MISSING, 2] > 0).sum()),
        "issued": int((a[:, :, 2] > 0).sum()),
        "late_or_unreached": int(len(first) - len(acquired)),
        "target_count": len(first),
        "median_first_ms": round(float(np.median(acquired) * 50), 3)
        if acquired
        else None,
        "return_one_frame": int(np.sum(a[:, np.array(BAD) + 1, 3] > 0)),
        "return_one_count": int(len(a) * len(BAD)),
        "max_error": round(float(errors[:, observed].max()), 4),
        "step_us": timing(a[:, :, 5]),
        "dropped_over_50ms": int((a[:, :, 5] > 50e6).sum()),
    }


def gates(stats):
    out = {}
    for key in ("pd", "smooth", "measure", "fused"):
        s = stats[key]
        out[key] = {
            "no_bad": not (
                s["bad_commands"] + s["duplicate_commands"] + s["stopped_commands"]
            ),
            "closed": s["mean_error"] < 0.45 * stats["off"]["mean_error"],
            "inside": s["inside_active"] >= 0.6 * s["steps"],
            "return": s["return_one_frame"] >= 0.90 * s["return_one_count"],
            "seconds": s["step_us"]["p95"] < 50000,
        }
    out["benefit"] = {
        "matched_gain_error": stats["fused"]["mean_error"]
        < stats["smooth"]["mean_error"],
        "matched_gain_inside": stats["fused"]["inside_active"]
        >= stats["smooth"]["inside_active"],
        "matched_gain_speed": stats["fused"]["mean_speed"]
        <= stats["smooth"]["mean_speed"],
    }
    return out


def run(pilot):
    series = {k: [] for k in METHODS}
    with TemporaryDirectory() as d:
        folder = Path(d)
        for name, data in release.models().items():
            (folder / name).write_bytes(data)
        sensor = Sensor(folder)
        for j in range(4 if pilot else COUNT):
            room = stage.Room((3_703_028 if pilot else START) + j, not pilot)
            gain = 1.0 if pilot else (0.78, 1.0, 1.24)[j % 3]
            # Rotate order across maps to share cold-start and scheduling costs.
            n = j % len(METHODS)
            for key in METHODS[n:] + METHODS[:n]:
                series[key].append(play(room, sensor, key, gain))
            print("Camera", j + 1, flush=True)
    stats = {k: summary(v) for k, v in series.items()}
    return {
        "pilot": pilot,
        "stats": stats,
        "gates": gates(stats),
        "per_gain": {}
        if pilot
        else {
            str(g): {k: summary(v[i::3]) for k, v in series.items()}
            for i, g in enumerate((0.78, 1.0, 1.24))
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.freeze:
        dump(PLAN, protocol())
        return
    if not a.pilot and protocol() != json.loads(PLAN.read_bytes()):
        raise ValueError("Model changed")
    result = run(a.pilot)
    dump(
        a.out or (TEST.with_name("motion-optics-pilot.json") if a.pilot else TEST),
        result,
    )
    print(result["gates"])


if __name__ == "__main__":
    main()
