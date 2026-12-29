"""Replay one validation trajectory using the deployable JVM, with no game code.

Inputs for the bit-level parity audit use the *same* YUV420 observation.
The separate end-user RGB run includes conversion and image feature extraction.
Neither timed loop includes OpenGL readback or scheduling the game's tick.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from bench.motion_cache import kernel
from bench.motion_eval import apply, dump, load, output
from bench.train_motion import metric
from scripts.vpt_stream import video
from shira.motion import decode

PACKAGE = "dev.shiro.motion"
CONTROLLER = Path("integrations/motion/src/dev/shiro/motion/Controller.java")
CHECK = Path("bench/MotionCheck.java")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_java(folder, binary):
    output_dir = folder / "shiro"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "motion.bin").write_bytes(binary)
    subprocess.run(
        [
            "java",
            "-m",
            "jdk.compiler/com.sun.tools.javac.Main",
            "-source",
            "21",
            "-target",
            "21",
            "-d",
            str(folder),
            str(CONTROLLER),
            str(CHECK),
        ],
        check=True,
    )


def replay(folder, raw, kind, warm, cpu=None):
    dest = folder / (kind + ".bin")
    prefix = [] if cpu is None else ["taskset", "-c", str(cpu)]
    flags = [
        "-XX:ActiveProcessorCount=1",
        "-XX:-UseSuperWord",
        "-XX:UseAVX=0",
        "-XX:+UseSerialGC",
        "-Xms14m",
        "-Xmx24m",
        "-cp",
        str(folder),
    ]
    cmd = prefix + [
        "java",
        *flags,
        PACKAGE + ".MotionCheck",
        kind,
        str(warm),
        str(raw),
        str(dest),
    ]
    r = subprocess.run(cmd, check=True, capture_output=True, text=True)
    rows = {}
    for line in r.stdout.splitlines():
        label, *numbers = line.split()
        if label in ("first", "load"):
            rows[label + "_ms"] = int(numbers[0]) / 1e6
        elif label in (kind, "cpu"):
            if int(numbers[0]) != warm or len(numbers) != 8:
                raise AssertionError("timing measurements")
            stats = dict(
                zip(
                    ("p50", "p95", "p99", "p99.9", "max"),
                    [int(n) / 1e6 for n in numbers[2:7]],
                    strict=True,
                )
            )
            stats["ticks_ge_50ms"] = int(numbers[-1])
            rows["cpu_ms" if label == "cpu" else "wall_ms"] = stats
            rows["frames"] = int(numbers[1])
    pred = np.fromfile(dest, dtype=">f4").reshape(-1, 53).astype("f")
    if (
        not np.isfinite(pred).all()
        or len(pred) != rows["frames"]
        or np.any(pred[0, 50:])
    ):
        raise AssertionError("non-finite, short or unsafe stream")
    return pred, {"warmup": warm, **rows}


def actions(pred):
    k = decode(pred[:, :50])[0]
    mask = pred[:, 50].astype(int)
    k[:, :7] = (mask[:, None] >> np.arange(7)) & 1
    if np.any(
        k[:, 0] * k[:, 1] + k[:, 2] * k[:, 3] + k[:, 5] * (1 - k[:, 0] + k[:, 6])
    ):
        raise ValueError("contradictory keys")
    return k, pred[:, 51:]


def compare(net, frames, decision, java):
    x = kernel()[0](frames)
    z = output(net, x)
    kk, aa = apply(*decode(z)[:2], decision)
    kk[0, :7] = 0
    aa[0, :] = 0
    key, ang = actions(java)
    gap = abs(z - java[:, :50])
    return {
        "logits_abs_max": float(gap.max()),
        "logits_abs_mean": float(gap.mean()),
        "frames_different_keys": int(np.sum(np.any(key[:, :7] != kk[:, :7], axis=1))),
        "angle_abs_max_deg": float(abs(aa - ang).max()),
        "angle_abs_mean_deg": float(abs(aa - ang).mean()),
    }


def raw_rgb(row, folder, video_path):
    movie = video_path
    if movie is None:
        movie = folder / "sample.mp4"
        video(row, movie)
    if digest(movie) != row["sha256"]:
        raise ValueError("RGB roundtrip requires the same movie")
    raw = folder / "clip.rgb"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
            str(movie),
            "-an",
            "-filter_threads",
            "1",
            "-vf",
            "scale=128:72:flags=area,format=rgb24",
            "-fps_mode",
            "passthrough",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-y",
            str(raw),
        ],
        check=True,
    )
    if raw.stat().st_size != row["count"] * 128 * 72 * 3:
        raise ValueError("incomplete RGB clip")
    return raw


def run(a, folder):
    net = load(a.weights)
    report = json.loads(a.dev.read_text())
    if report["part"] != "dev" or report["weights"] != digest(a.weights):
        raise ValueError("calibration model mismatch")
    binary = dump(net, report["decision"])
    if hashlib.sha256(binary).hexdigest() != report["export"]:
        raise ValueError("export mismatch")
    compile_java(folder, binary)
    with np.load(a.clip, allow_pickle=False) as data:
        meta = json.loads(data["meta"].tobytes())
        if meta["part"] != "dev":
            raise ValueError("use a development episode")
        frames = data["frames"]
        truth = data["actions"]
    yuv = folder / "clip.yuv"
    frames.tofile(yuv)
    java, pipe = replay(folder, yuv, "yuv", a.warm, a.core)
    parity = compare(net, frames, report["decision"], java)
    if (
        parity["frames_different_keys"]
        or parity["logits_abs_max"] > 0.002
        or parity["angle_abs_max_deg"] > 0.002
    ):
        raise AssertionError(parity)
    values = {
        "clip": meta["episode"],
        "frames": len(frames),
        "controller_sha256": digest(CONTROLLER),
        "tester_sha256": digest(CHECK),
        "weights": report["export"],
        "platform": platform.system() + " " + platform.machine(),
        "jvm": subprocess.run(
            ["java", "-version"], text=True, capture_output=True, check=True
        ).stderr.splitlines()[0],
        "affinity": a.core,
        "max_heap_MiB": 24,
        "settings": "Serial GC, 1 processor, AVX and SuperWord disabled. CPU clock includes clock reads. Wall time excludes disk, GL capture, render, engine, input application and JVM startup.",
        "yuv_parity": parity,
        "yuv_replay": pipe,
        "yuv_summary": metric(truth, *actions(java), 0.5),
    }
    if a.rgb:
        rgb = raw_rgb(meta, folder, a.video)
        results = []
        baseline = None
        for warmup in [0] + [a.warm] * a.repeat:
            raw, timed = replay(folder, rgb, "rgb", warmup, a.core)
            results.append(timed)
            if baseline is None:
                baseline = raw
            elif not np.array_equal(baseline, raw):
                raise AssertionError("output changes with replay/JIT")
        values["rgb_replay"] = results
        values["rgb_summary"] = metric(truth, *actions(baseline), 0.5)
        if a.telemetry:
            a.telemetry.parent.mkdir(parents=True, exist_ok=True)
            baseline.astype(">f4").tofile(a.telemetry)
    return values


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=Path("models/motion-v2.npz"))
    p.add_argument("--dev", type=Path, default=Path("reports/motion_v2_dev.json"))
    p.add_argument("--clip", type=Path, default=Path("data/cache/vpt/c07-00478.npz"))
    p.add_argument(
        "--rgb",
        action="store_true",
        help="also use 128x72 RGB, fetching the pinned episode if needed",
    )
    p.add_argument("--video", type=Path)
    p.add_argument("--core", type=int)
    p.add_argument("--temp", type=Path)
    p.add_argument("--telemetry", type=Path)
    p.add_argument("--warm", type=int, default=2200)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with tempfile.TemporaryDirectory(dir=args.temp) as t:
        result = run(args, Path(t))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result["yuv_parity"])
    print(*result.get("rgb_replay", []), sep="\n")
