"""Measure the scale of suppressed turns with real Trial orders on known traces."""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_brush as brush
from bench import motion_brush_jvm as jvm
from bench import motion_drift as drift
from bench import motion_packed as cpu
from bench import motion_pulse_cache as cache
from bench.personal_timing_report import dump
from scripts import minecraft

VIEW = Path("bench/BrushView.java")
STARTS = ((0, 0), (0, 180), (0, 720), (0, 10000), (-89.99, 0), (89.99, 0))
FOV = 70
REPS = 6
INPUT = np.dtype(
    [
        ("fresh", "?"),
        ("keys", "u1"),
        ("proposal", ">f4", (2,)),
        ("rate", ">f4"),
        ("history", ">f4", (91,)),
    ]
)
POSE = np.dtype([("omit", "?"), ("old", ">f4", (2,)), ("filtered", ">f4", (2,))])


def inputs(z, commands):
    # Only proposals and prior observations. No demonstration or action labels.
    if z.ndim != 2 or z.shape[-1] != 160 or (z["age"] < 0).any():
        raise ValueError("Need full live windows")
    info = np.zeros(z.shape, dtype=INPUT)
    info["fresh"] = z["age"] == 0
    info["keys"] = z["fresh"]
    info["proposal"] = commands
    info["rate"] = drift.fraction(z["age"])
    info["history"] = drift.features(z)[0]
    return struct.pack(">i", info.size) + info.tobytes()


def simulate(pose, initial, commands):
    """Independent single-precision check of clamp and addition in Trial."""
    previous = np.roll(pose, 1, axis=-2).astype("f")
    previous[:, 0] = initial
    expected = previous + np.clip(
        commands.astype("f"), np.array([-9, -14], "f"), np.array([9, 14], "f")
    )
    expected[..., 0] = np.clip(expected[..., 0], -90, 90)
    if not np.array_equal(pose, expected):
        raise ValueError("Order arithmetic")
    return pose.astype("d") - previous.astype("d")


def separation(raw, filtered):
    """Angular distance between two camera axes. Includes yaw scaling at the pole."""
    a, b = np.deg2rad(raw.astype("d")), np.deg2rad(filtered.astype("d"))
    d = np.sin((a - b) * 0.5) ** 2
    c = d[..., 0] + np.cos(a[..., 0]) * np.cos(b[..., 0]) * d[..., 1]
    return 2 * np.arcsin(np.sqrt(np.clip(c, 0, 1)))


def pixels(angle, height, vertical=FOV):
    if (
        height <= 0
        or not (0 < vertical < 180)
        or np.any(angle >= np.pi / 2)
        or np.any(angle < 0)
    ):
        raise ValueError("Projection")
    return 0.5 * height * np.tan(angle) / np.tan(np.deg2rad(vertical * 0.5))


def series(z, y, commands, take, record, start):
    raw, filtered = record["old"], record["filtered"]
    if not np.array_equal(record["omit"], take):
        raise ValueError("Brush decisions differ")
    d = simulate(raw, start, commands)
    f = simulate(filtered, start, np.where(take[..., None], 0, commands))
    if f[take].any():
        raise ValueError("Movement added")
    base = brush.labels(y, d)
    changed = (d != 0).any(-1)
    rest = base[..., 1] & take
    useful = base[..., 5] & take
    gap = separation(raw, filtered)
    one_step = separation(raw, (raw.astype("d") - d))
    a = np.abs(raw.astype("d") - filtered.astype("d")).sum(-1)
    g = abs(y[..., -2:]).astype("d").sum(-1) - abs(y[..., -2:] - d).sum(-1)
    projection = {}
    for h in (720, 1080, 2160):
        diff = pixels(gap, h)
        original = pixels(one_step[rest], h)
        projection[str(h)] = {
            "peak_center_shift_px": float(diff.max()),
            "attempts_with_at_least_half_px": int((diff.max(-1) >= 0.5).sum()),
            "attempts_with_at_least_one_px": int((diff.max(-1) >= 1).sum()),
            "rest_original_p50_p95_max_px": np.quantile(
                original, [0.5, 0.95, 1]
            ).tolist(),
            "rest_steps_at_least_quarter_px": int((original >= 0.25).sum()),
        }
    return {
        "start_pitch_yaw_deg": list(start),
        "omitted_after_rounding": int((take & changed).sum()),
        "rest_omitted_after_rounding": int((rest & changed).sum()),
        "helpful_omitted_after_rounding": int(useful.sum()),
        "lost_benefit_deg_after_rounding": float(g[useful].sum()),
        "peak_abs_sum_deg": float(a.max()),
        "peak_ray_difference_deg": float(np.rad2deg(gap).max()),
        "projection": projection,
    }


def probe(raw, z, take):
    dt = np.dtype(
        [("hits", ">i8"), ("bytes", ">i8"), ("paired_ns", ">i8", (*z.shape, 2))]
    )
    series = np.frombuffer(raw, dt)
    if len(series) != REPS or not (series["hits"] == take.sum()).all():
        raise ValueError("Nonrepeatable gate")
    clocks = series["paired_ns"][:, z["age"] == 0].reshape(-1, 2)
    if np.any(clocks <= 0) or series["paired_ns"][:, z["age"] != 0].any():
        raise ValueError("Missing clocks")
    wall, thread = clocks.T
    return {
        "wall": cpu.latency(wall.tolist()),
        "thread_including_timer_overhead": cpu.latency(thread.tolist()),
        "thread_at_wall_peak_us": round(float(thread[wall.argmax()]) / 1000, 3),
        "over_1ms_wall": int((wall > 1_000_000).sum()),
        "over_1ms_cpu": int((thread > 1_000_000).sum()),
        "wall_over_1ms_with_under_100us_cpu": int(
            ((wall > 1_000_000) & (thread < 100_000)).sum()
        ),
        "bytes_per_pass": series["bytes"].tolist(),
    }


def measure(root, jar, folder):
    records = [cache.load(root, r) for r in cache.known("dev")]
    z, y = (np.concatenate(a) for a in zip(*records, strict=True))
    z = z[:, 0]
    c = drift.correct(z, drift.decode(drift.WEIGHTS.read_bytes()))
    take = brush.decisions(z, c, brush.decode(brush.WEIGHTS.read_bytes()))["brush"]
    brush.validate(z, c, take)
    blob = inputs(z, c)
    cp = jvm.compile_at(folder, jar)
    minecraft.compile_sources([VIEW], folder, cp)

    def run(task, *args):
        return subprocess.check_output(
            cpu.command(cp, "default", "BrushView", task, *args), input=blob
        )

    poses = np.frombuffer(
        run("poses", *[v for start in STARTS for v in start]), dtype=POSE
    ).reshape(len(STARTS), *z.shape)
    return {
        "source": cpu.sha(VIEW),
        "jar": jvm.KNOWN,
        "weights": cpu.sha(brush.WEIGHTS),
        "surface": "Linux Java 21, Motion v3.1 Trial.commit in isolated JVM. Cached motor proposals with Python Drift, Java Brush. Known development only. No live game, game rendering or profile.",
        "measurement": "Per-call System.nanoTime inside ThreadMXBean calls for fresh observations including fast exits. Three warm-up passes. No model, GL or Trial in timing.",
        "cpus_available": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "cache": "dev",
        "schedule": "20",
        "window": cache.TICKS,
        "windows": len(z),
        "ticks": int(z.size),
        "omitted": int(take.sum()),
        "omitted_at_rest": int((take & brush.labels(y, c)[..., 1]).sum()),
        "vertical_fov": FOV,
        "timing": probe(run("probe"), z, take),
        "starts": [
            series(z, y, c, take, p, start)
            for p, start in zip(poses, STARTS, strict=True)
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "jar", "cache", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    with TemporaryDirectory(dir=args.work) as tmp:
        dump(args.output, measure(args.cache, args.jar, Path(tmp)))
