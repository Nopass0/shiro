"""Compare Drift and Packed in clean Java 21 processes. No SDK or network needed."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics as stats
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import minecraft
from scripts import motion_packed as build

ROOT = build.REPO
PROBE = ROOT / "bench/PackedProbe.java"
MODEL = ROOT / "models/motion/timing.bin"
DRIFT = ROOT / "models/motion/drift.bin"
CHECKS = (
    (MODEL, "c47e7792e2053c942db389f318181ada76ba8cc5adf481eeba5f6c10ddbec5c9"),
    (DRIFT, "af7743c9628ff99c82b456887e0d591e5857068728e69097b5dc4512fcb02612"),
)
CYCLE = 160 * 6
WARM = 3 * CYCLE
ROUNDS = 6
PAIRS = 4
MODES = {"scalar": ["-XX:-UseSuperWord", "-XX:UseAVX=0"], "default": []}


def sha(path):
    data = (
        path.read_text("utf8").encode() if path.suffix == ".java" else path.read_bytes()
    )
    return build.fresh.sha(data)


def standalone(root):
    for path, digest in CHECKS:
        if sha(path) != digest:
            raise ValueError(f"Changed binary weights in {path.name}")
    cp = {}
    for version, sources in [
        ("drift", [build.CONTROLLER, build.drift.SOURCE]),
        ("packed", [*build.sources(root), ROOT / "bench/PackedCheck.java"]),
    ]:
        folder = root / version
        resources = folder / "shiro"
        resources.mkdir(parents=True)
        (resources / "motion.bin").write_bytes(MODEL.read_bytes())
        (resources / "drift.bin").write_bytes(DRIFT.read_bytes())
        minecraft.compile_sources([*sources, PROBE], folder, [])
        cp[version] = [folder]
    return cp


def command(cp, mode, task, *args):
    return [
        *minecraft.java_cmd(),
        "-Xverify:all",
        "-XX:+UseSerialGC",
        *MODES[mode],
        "-cp",
        os.pathsep.join(map(str, cp)),
        "dev.shiro.motion." + task,
        *map(str, args),
    ]


def digest(raw, n=3200):
    fields = raw.decode("ascii").split()
    if (
        len(fields) != 3
        or fields[:2] != ["CHECK", str(n)]
        or len(fields[2]) != 64
        or any(c not in "0123456789abcdef" for c in fields[2])
    ):
        raise ValueError("Incomplete coverage")
    return fields[2]


def check(cp, mode):
    passed = subprocess.check_output(command(cp["packed"], mode, "PackedCheck"))
    if not passed.startswith(b"Packed 65536"):
        raise ValueError("Expected PackedCheck")
    results = {
        v: digest(subprocess.check_output(command(c, mode, "PackedProbe", "verify", 0)))
        for v, c in cp.items()
    }
    if len(set(results.values())) != 1:
        raise ValueError(f"Different Java outputs in {mode} mode")
    return results["drift"]


def latency(values):
    if not values or min(values) <= 0:
        raise ValueError("Invalid clock")
    s = sorted(values)
    return {
        "n": len(s),
        "mean_us": round(stats.fmean(s) / 1000, 3),
        "p50_p95_p99_max_us": [
            round(s[math.ceil(q * len(s)) - 1] / 1000, 3)
            for q in (0.5, 0.95, 0.99, 1.0)
        ],
        "over_50ms": sum(x > 50_000_000 for x in s),
    }


def read(raw):
    n = ROUNDS * CYCLE
    warm, check, wall, cpu, alloc, *times = struct.unpack(f">QQ{n + 3}q", raw)
    if min(cpu, wall, alloc, *times) <= 0 or wall < sum(times):
        raise ValueError("Impossible timing data")
    return (
        (warm, check),
        times,
        {
            "wall_mean_us": round(wall / n / 1000, 3),
            "calling_thread_cpu_us": round(cpu / n / 1000, 3),
            "calling_thread_bytes": round(alloc / n, 3),
        },
    )


def timed(cp, mode):
    digest = check(cp, mode)
    expected = None
    total = {k: [] for k in cp}
    measures = {k: [] for k in cp}
    for index in range(PAIRS):
        order = list(cp) if index % 2 == 0 else list(reversed(cp))
        for name in order:
            raw = subprocess.check_output(
                command(cp[name], mode, "PackedProbe", "time", ROUNDS)
            )
            fingerprints, samples, clocks = read(raw)
            if expected is None:
                expected = fingerprints
            if expected != fingerprints:
                raise ValueError("Different control sequence while timing")
            total[name].extend(samples)
            measures[name].append(clocks)
            print(
                mode,
                index + 1,
                name,
                clocks["calling_thread_cpu_us"],
                round(stats.median(samples) / 1000, 2),
                flush=True,
            )
    result = {
        "state_sha256": digest,
        "decision_checks": [f"{v:016x}" for v in expected],
    }
    for name, runs in measures.items():
        result[name] = {
            "processes": runs,
            "latency": latency(total[name]),
            "means": {k: round(stats.fmean(x[k] for x in runs), 3) for k in runs[0]},
        }
    result["paired_cpu_savings_pct"] = [
        round(100 * (1 - b["calling_thread_cpu_us"] / a["calling_thread_cpu_us"]), 3)
        for a, b in zip(measures["drift"], measures["packed"], strict=True)
    ]
    return result


def run(root):
    jdk = subprocess.check_output(
        [minecraft.java_cmd()[0], "-version"], stderr=subprocess.STDOUT, text=True
    ).splitlines()
    if 'version "21' not in jdk[0]:
        raise ValueError("Use JDK 21")
    cpu = os.getenv("SHIRO_PACKED_CPU", "")
    if not cpu and platform.system() == "Linux":
        cpu = next(
            (
                s.partition(":")[2].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            "",
        )
    cp = standalone(root)
    data = {mode: timed(cp, mode) for mode in MODES}
    return {
        "platform": [
            platform.system(),
            platform.release(),
            platform.version(),
            platform.machine(),
        ],
        "cpu": cpu,
        "jdk": jdk,
        "active_processor_count": 1,
        "mode_flags": MODES,
        "source_sha256": {
            p.name: sha(p)
            for p in [
                PROBE,
                build.PACKED,
                ROOT / "bench/PackedCheck.java",
                root / "Controller.java",
                root / "Drift.java",
                MODEL,
                DRIFT,
            ]
        },
        "protocol": "Clean JVM per measurement. Alternate order in each pair. No capture or game. Five synthetic RGB streams, six scenes of 160 ticks per cycle. CPU and allocation counters for calling Java thread only. All samples included.",
        "parity_frames_per_mode": 3200,
        "pairs": PAIRS,
        "warm_frames_per_process": WARM,
        "timed_frames_per_process": CYCLE * ROUNDS,
        "results": data,
    }


def save(path, result):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    if args.report.exists():
        p.error("Use a new report")
    with TemporaryDirectory() as tmp:
        save(args.report, run(Path(tmp)))
