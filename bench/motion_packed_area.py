"""Measure a laboratory-only fragment shader. Never add shaders to the mod."""

from __future__ import annotations

import argparse
import math
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_packed as cpu
from bench.motion_pulse_cache import JAVA as PULSE
from bench.personal_timing_report import dump
from scripts import motion_packed as build
from scripts.motion_packed_zip import KNOWN

SOURCES = (Path("bench/PackedSample.java"), Path("bench/PackedArea.java"), PULSE)
WARM = 8
TIMED = 48
SIZES = (
    (512, 288),
    (854, 480),
    (1280, 720),
    (1366, 768),
    (1600, 900),
    (1920, 1080),
    (1920, 1200),
    (2560, 1440),
)
CHANNELS = 128 * 72 * 3
METHODS = ("pyramid", "fused", "single")


def parse(raw):
    offset = 0

    def unpack(format_string):
        nonlocal offset
        fmt = struct.Struct(">" + format_string)
        row = fmt.unpack_from(raw, offset)
        offset += fmt.size
        return row

    if unpack("III") != (len(SIZES), WARM, TIMED):
        raise ValueError("Incomplete probe")
    result = {}
    for width, height in SIZES:
        w, h, n, build_ns = unpack("IIIQ")
        if (
            (w, h) != (width, height)
            or n != 2 ** int(math.log2(min(8, w // 128, h // 72)))
            or build_ns <= 0
        ):
            raise ValueError("Wrong dimensions")
        timers = []
        groups = {m: [] for m in METHODS[1:]}
        for _ in range(WARM + TIMED):
            timers.append(unpack("QQQ"))
            for observations in groups.values():
                diff, mx, total, action, mask = unpack("IIQII")
                if (
                    diff > CHANNELS
                    or mx > 255
                    or total < diff
                    or total > diff * mx * mx
                    or action > 1
                    or mask > action
                ):
                    raise ValueError("Bad detector readout")
                observations.append((diff, mx, total, action, mask))
        stats = {}
        for j, m in enumerate(METHODS):
            stats[m] = {
                "cold_us": round(timers[0][j] / 1e3, 3),
                "warm": cpu.latency([x[j] for x in timers[WARM:]]),
            }
            if m != "pyramid":
                values = np.array(groups[m], dtype="i8")
                diff, mx, total, action, mask = map(int, values.sum(0))
                stats[m].update(
                    {
                        "different_rgb_bytes": diff,
                        "max_abs_channel": int(values[:, 1].max()),
                        "rmse": round(math.sqrt(total / (len(timers) * CHANNELS)), 6),
                        "different_frames": int((values[:, 0] > 0).sum()),
                        "different_decisions": action,
                        "different_key_proposals": mask,
                    }
                )
        result[f"{w}x{h}"] = {
            "sample_side": n,
            "fused_compile_us": round(build_ns / 1e3, 3),
            "frames": len(timers),
            "bytes_per_method": CHANNELS * len(timers),
            "methods": stats,
        }
    if offset != len(raw):
        raise ValueError("Unexpected data")
    return result


def run(root, cp):
    if cpu.sha(cp[0]) != KNOWN:
        raise ValueError("Expected exact released JAR")
    path = root / "area.bin"
    cmd, env = build.fresh.java_command(root, cp, "PackedArea", path, egl=True)
    log = subprocess.check_output(cmd, env=env, text=True)
    renderer = next(x for x in log.splitlines() if x.startswith("Headless GL"))
    if "Real GL-to-Controller" not in log or log.count("Compared ") != len(SIZES):
        raise ValueError("Incomplete headless measurement")
    results = parse(path.read_bytes())
    return {
        "jar": KNOWN,
        "renderer": renderer,
        "sources": {p.name: cpu.sha(p) for p in SOURCES},
        "protocol": "Synthetic RGBA8 procedural noise, checker, stripes and moving rectangles. Owned EGL context with controlled GL state. Alternate order by cyclic rotation. glFinish before triplet. Measure drawing reduction, synchronous read and CPU copy without rendering, erasing, controller or game. First call and shader construction separate. Warm medians are not a production prediction.",
        "warmup": WARM,
        "timed": TIMED,
        "sizes": results,
        "identical": all(
            k["methods"]["fused"]["different_rgb_bytes"] == 0
            and k["methods"]["fused"]["different_decisions"] == 0
            for k in results.values()
        ),
        "production_changes": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "sdk", "output"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.work) as tmp:
        folder = Path(tmp)
        _, paths = build.compile_at(folder, args.sdk, False, True, SOURCES)
        dump(args.output, run(folder, paths))
