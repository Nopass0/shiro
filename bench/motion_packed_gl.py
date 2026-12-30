"""Pair two packaged Drift variants on synthetic color textures and known VPT."""

from __future__ import annotations

import argparse
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_drift_jvm as replay
from bench import motion_packed as cpu
from bench import motion_pulse_cache as cache
from scripts import motion_packed as build

PACKED = "15d4f58c45cb3de743bc952369fe4c528a144a4b396f840cbd70f7631f1a2e81"
FRAME = Path("bench/PackedFrame.java")
JAVA = (*replay.JAVA, cpu.PROBE, FRAME)
MODULES = ("drift", "packed")
KNOWN = "c10/00210"
RESOLUTIONS = (128, 1280, 1920)


def parse(raw):
    metrics = {}
    for w in RESOLUTIONS:
        width, height, n, check = struct.unpack(">iiiQ", raw[:20])
        if width != w or height != w * 9 // 16 or n != 320:
            raise ValueError("Texture dimensions")
        clock = np.frombuffer(raw[20 : 20 + n * 40], dtype=">i8").reshape(5, n)
        raw = raw[20 + n * 40 :]
        metrics[f"{w}x{height}"] = {
            "decisions": f"{check:016x}",
            "capture_to_decision": cpu.latency(clock[0].tolist()),
            "thread_cpu": cpu.latency(clock[1].tolist()),
            "read": cpu.latency(clock[2].tolist()),
            "inference": cpu.latency(clock[3].tolist()),
            "erase": cpu.latency(clock[4].tolist()),
            "warm_median_without_first_us": round(
                float(np.median(np.delete(clock[0], [0, 160]))) / 1e3, 3
            ),
            "cold_first_us": (clock[0, ::160] / 1e3).round(3).tolist(),
        }
    if raw:
        raise ValueError("Trailing benchmark data")
    return metrics


def frame_test(root, paths):
    reports = {}
    for name in ("packed", "drift"):
        path = root / (name + ".out")
        cmd, env = build.fresh.java_command(
            root, paths[name], "PackedFrame", path, egl=True
        )
        log = subprocess.check_output(cmd, env=env, text=True)
        reports[name] = (log, path)
    return frame_results(reports)


def frame_results(reports):
    info = {}
    version = None
    for name in ("packed", "drift"):
        log, path = reports[name]
        if (
            "Six late or stopped lessons passed" not in log
            or "Real GL-to-Controller" not in log
        ):
            raise ValueError("Missing timer or frame checks")
        gl = next(s for s in log.splitlines() if s.startswith("Headless GL "))
        if version is None:
            version = gl
        if gl != version:
            raise ValueError("GL environment")
        info[name] = parse(path.read_bytes())
        print(
            name,
            "capture",
            [
                (k, v["capture_to_decision"]["p50_p95_p99_max_us"][:2])
                for k, v in info[name].items()
            ],
            flush=True,
        )
    for res, v in info["drift"].items():
        if info["packed"][res]["decisions"] != v["decisions"]:
            raise ValueError("Different textures")
    return {
        "renderer": version,
        "protocol": "Alternating end-to-end Capture.next and a second direct path on each scene. glFinish before pair. 160 warm frames then 320 timed calls per resolution. Clear at 160-tick boundaries. Source rendering and the game engine are excluded.",
        "late_and_cancelled_lesson_checks_per_jar": 6,
        "paired": info,
    }


def immutable(root, paths):
    for i, label in enumerate(MODULES):
        cp = paths[label]
        if cpu.sha(cp[0]) != (build.v3.KNOWN, PACKED)[i]:
            raise ValueError("Wrong mod JAR")
        if any(
            (cp[1] / build.PREFIX / (stem + ".class")).exists()
            for stem in build.OLD | {"Packed"}
        ):
            raise ValueError("Shadow controller")
    if cpu.sha(root / build.fresh.JAR) != build.v3.v2.KNOWN:
        raise ValueError("Wrong Fresh comparator")


def verify_video(root, paths):
    row = next(r for r in cache.known("dev") if r["episode"] == KNOWN)
    if row["bytes"] > 65_000_000:
        raise ValueError("Movie size")
    meta, raw = cache.scan(row["group"], row["shard"], cache.split(), row["offset"])
    if any(row.get(k) != v for k, v in meta.items()):
        raise ValueError("Wrong source")
    with TemporaryDirectory(dir=root) as work:
        movie = Path(work) / "one.mp4"
        labels = Path(work) / "lesson.keys"
        file = Path(work) / "decisions.bin"
        digest = cache.video(row, movie)
        if row["bytes"] != movie.stat().st_size or digest != row["sha256"]:
            raise ValueError("Bad source")
        n = row["count"]
        print("Verified known dev movie", n, flush=True)
        signatures = {}
        for mode in cpu.MODES:
            for name in MODULES:
                cmd = cpu.command(paths[name], mode, "PackedProbe", "verify", n)
                signatures[(name, mode)] = cpu.digest(cache.pipe(movie, cmd), n)
                print(
                    name,
                    mode,
                    "diagnostic CPU digest",
                    signatures[(name, mode)][:12],
                    flush=True,
                )
        if len(set(signatures.values())) != 1:
            raise ValueError("VPT CPU numerical mismatch")
        labels.write_bytes(replay.support(raw, n))
        data = {}
        for name in MODULES:
            cp = [*paths[name], root / build.fresh.JAR]
            data[name] = replay.replay(root, cp, movie, file, n, labels)
            print(name, "all paired OpenGL replays passed", flush=True)
    old = data["drift"]
    new = data["packed"]
    for field in ("age", "fresh", "camera", "drift", "guard"):
        if old[field].tobytes() != new[field].tobytes():
            raise ValueError(f"Different paired decision output {field}")
    same = old[:, :, 0]["guard"] == old[:, :, 1]["guard"]
    if same.all():
        raise ValueError("No demonstration took effect")
    info = {}
    for idx, key in enumerate(cache.RATES):
        line = {}
        for name in MODULES:
            z = data[name][:, idx]
            valid = z["age"] == 0
            measured = z["ns"][..., 1][valid]
            if not np.all(measured > 0):
                raise ValueError("Clock")
            line[name] = cpu.latency(measured.tolist())
        sample = old[:, idx, 1]
        line["lesson_changed_buttons"] = int((~same[:, idx]).sum())
        line["query_ticks_per_arm"] = int(sample.size)
        line["stopped_pairs"] = int((sample["age"][:, -1] < 0).sum())
        line["fresh_after_lesson"] = int((sample["age"] == 0).sum())
        line["all_commands_after_lesson"] = int((sample["guard"] != 0).sum())
        info[key] = line
    return {
        "dev": KNOWN,
        "movie_bytes": row["bytes"],
        "movie_sha256": digest,
        "source_frames": n,
        "cpu_probe": "Raw bits of all 244 visual inputs, 39 outputs and 11 plan terms plus both decisions. Compared every frame using separate scalar/default VMs for both JARs.",
        "cpu_digest": next(iter(signatures.values())),
        "open_gl": "Compare both camera axes before and after correction, raw and committed key mask and age exactly. Run cold and after a demonstration in each schedule. Shared Fresh comparison JAR at the end of each classpath for FreshReplay only.",
        "pairs": int(old.shape[0]),
        "query_ticks": int(old.size),
        "bitwise_differences": 0,
        "rates": info,
    }


def measure(root, paths):
    immutable(root, paths)
    build.verify(root, paths["packed"], True)
    return {
        "jar_sha256": {name: cpu.sha(cp[0]) for name, cp in paths.items()},
        "bench_sha256": {p.name: cpu.sha(p) for p in JAVA},
        "synthetic": frame_test(root, paths),
        "replay": verify_video(root, paths),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        paths = dict(
            zip(
                MODULES,
                build.compile_at(root, args.sdk, False, True, JAVA),
                strict=True,
            )
        )
        cpu.save(args.out, measure(root, paths))
