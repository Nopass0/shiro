"""Validate Timing JAR personalization on a development video, including every decision."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

from bench.motion_cache import kernel
from bench.motion_coach import SCORE, SHOW
from bench.motion_coach_java import FILE, yuv
from bench.motion_eval import load
from bench.motion_java import PACKAGE
from bench.personal_timing import (
    BASE,
    MODELS,
    ROLES,
    infer,
    select,
    solve,
    support_stats,
    windows,
)
from bench.personal_timing_report import (
    CONTROLLER,
    DEV,
    build,
    dump,
    infer_actions,
)
from scripts.minecraft import compile_sources

FLAGS = [
    "-XX:ActiveProcessorCount=1",
    "-XX:-UseSuperWord",
    "-XX:UseAVX=0",
    "-XX:+UseSerialGC",
    "-Xms14m",
    "-Xmx24m",
]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def jvm(jar, folder, tape, n):
    outfile = folder / "out"
    subprocess.run(
        [
            "java",
            *FLAGS,
            "-cp",
            os.pathsep.join([str(jar), str(folder)]),
            PACKAGE + ".CoachCheck",
            str(tape),
            str(outfile),
        ],
        check=True,
    )
    data = outfile.read_bytes()
    dtype = np.dtype(
        [
            ("bias", ">f4", (7,)),
            ("steps", [("key", ">i4"), ("angle", ">f4", (2,))], (SCORE,)),
        ]
    )
    if len(data) != n * dtype.itemsize + 12 * 8:
        raise ValueError("Truncated Java trace")
    slots = np.frombuffer(data, dtype=dtype, count=n)
    times = np.frombuffer(data, offset=n * dtype.itemsize, dtype=">i8").reshape(3, 4)
    return slots, times


def check(path, features, jars, output):
    torch.set_num_threads(1)
    with np.load(features, allow_pickle=False) as f:
        meta = json.loads(f["meta"].tobytes())
        if meta != select("dev")[meta["episode"]]:
            raise ValueError("Development episode required")
        # Read only the warmup/demonstration labels. No labels for the
        # prediction half of the adaptation trial enter either controller.
        indices = list(windows(meta["count"]))
        keys = np.array([f["y"][i : i + SHOW, :7] for i, _ in indices], np.float32)
    rgb = np.memmap(path, dtype="B", mode="r", shape=(meta["count"], 72, 128, 3))
    if path.stat().st_size != rgb.nbytes or len(indices) < 4:
        raise ValueError("Wrong RGB stream")
    report = {
        "episode": meta["episode"],
        "rgb": digest(path),
        "frames": len(rgb),
        "windows": len(indices),
        "taught_each": len(indices) * SHOW,
        "predicted_each": len(indices) * SCORE,
        "flags": FLAGS,
        "runtime": "OpenJDK 21, 1 CPU, shared host. No game tick or GPU readback.",
        "source": digest(CONTROLLER),
        "timed_each": (len(indices) - 2) * SHOW,
        "results": {},
    }
    spec = json.loads(DEV.read_bytes())["shared"]["spec"]
    net = load(BASE)
    with TemporaryDirectory() as root:
        work = Path(root)
        fn = build(work)
        observe, report["kernel"] = kernel(work)
        tape = work / "frames"
        x = []
        bits = keys.astype("i") @ (1 << np.arange(7))
        with tape.open("xb") as f:
            f.write(len(indices).to_bytes(4, "big"))
            for i, (demo, query) in enumerate(indices):
                for j, mask in enumerate(bits[i]):
                    f.write(rgb[demo + j].tobytes())
                    f.write(bytes([int(mask)]))
                f.write(rgb[query : query + SCORE].tobytes())
                x.extend(
                    observe(yuv(rgb[start : start + SHOW])) for start in (demo, query)
                )
        for policy in ROLES:
            jar = jars / f"shiro-motion-1.21.1-{policy}.jar"
            with ZipFile(jar) as z:
                if (
                    z.read("shiro/motion.bin")
                    != (MODELS / f"{policy}.bin").read_bytes()
                ):
                    raise ValueError("Wrong bundled controller")
            # The JAR is first on the classpath. Only CoachCheck is compiled here.
            compile_sources([FILE], work, [jar])
            result, times = jvm(jar, work, tape, len(indices))
            prediction = infer(net, np.array(x), policy).reshape(-1, 2, SHOW, 27)
            bias = solve(support_stats(prediction[:, 0], keys), spec)
            adapt = bias[1].copy()
            adapt[:, [0, 4]] = bias[0]
            k, angle = infer_actions(fn, prediction[:, 1], bias, policy)
            expected = k[:, :, :7] @ (1 << np.arange(7))
            bad = int(np.sum(expected != result["steps"]["key"]))
            bias_gap = float(abs(adapt - result["bias"]).max())
            angle_gap = float(abs(angle - result["steps"]["angle"]).max())
            if bad or not (bias_gap < 1e-4 and angle_gap < 1e-3):
                raise ValueError(
                    f"{policy} diverged in {bad} masks, offsets {bias_gap}, rotation {angle_gap}"
                )
            report["results"][policy] = {
                "jar": digest(jar),
                "weights": digest(MODELS / f"{policy}.bin"),
                "key_mismatches": bad,
                "max_offset_error": bias_gap,
                "max_angle_gap_deg": angle_gap,
                "ns_p50_p95_p99_max": dict(
                    zip(
                        ("with_update", "application", "update_only"),
                        times.tolist(),
                        strict=True,
                    )
                ),
            }
            print(policy, bad, bias_gap, angle_gap, times[1].tolist(), flush=True)
    dump(output, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rgb", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--jars", type=Path, default=Path("integrations/motion/build"))
    args = p.parse_args()
    check(args.rgb, args.features, args.jars, args.output)


if __name__ == "__main__":
    main()
