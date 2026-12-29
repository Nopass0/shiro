"""Single-threaded Rust / Java / PyTorch parity on the same camera stream.

From the repo root, with JDK 21, g++, FFmpeg and rustc on PATH:
    python -m bench.motion_rust --core 2 --fetch --out runs/motion-rust.json
Use --video <existing episode c07/00478> for an offline run. Without either
flag only the small, deterministic edge-case stream is exercised. No game is
run. The temporary RGB observations and per-tick predictions are never saved
in the report. Keep the report separate from the training and test scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from bench.motion_cache import KERNEL, kernel
from bench.motion_eval import apply, dump, load
from bench.motion_java import (
    CHECK,
    CONTROLLER,
    actions,
    compile_java,
    digest,
    raw_rgb,
    replay,
)
from shira.motion import decode

SOURCE = Path("src/voxel/motion.rs")
DRIVER = Path("bench/MotionRust.rs")
BINARY = Path("integrations/motion/resources/shiro/motion.bin")
NPZ = Path("models/motion-v2.npz")
CLIP = "c07/00478"
SHAPE = (72, 128, 3)
RGB = 128 * 72 * 3


def build(directory, binary=BINARY):
    """Compile the unmodified include_bytes! paths in a private source tree."""
    output = directory / "run"
    for src, dst in (
        (SOURCE, SOURCE),
        (DRIVER, DRIVER),
        (binary, BINARY),
        (Path("models/motion-slalom.bin"), Path("models/motion-slalom.bin")),
    ):
        (directory / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, directory / dst)
    subprocess.run(
        [
            "rustc",
            "--edition",
            "2021",
            "-O",
            "-C",
            "target-cpu=x86-64",
            str(directory / DRIVER),
            "-o",
            str(output),
        ],
        check=True,
    )
    return output


def drive(exe, raw, warm, core, trace=None):
    dst = exe.parent / "predictions.bin"
    cmd = [] if core is None else ["taskset", "-c", str(core)]
    cmd.extend([str(exe), str(raw), str(dst), str(warm)])
    if trace is not None:
        cmd.append(str(trace))
    lines = subprocess.run(
        cmd, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    result = {"warmup": warm, "frames": raw.stat().st_size // RGB}
    for line in lines:
        key, *numbers = line.split()
        if key == "rgb":
            if (
                list(map(int, numbers[:2])) != [warm, result["frames"]]
                or len(numbers) != 8
            ):
                raise ValueError("Rust sample count")
            result["wall_ms"] = dict(
                zip(
                    ("p50", "p95", "p99", "p99.9", "max"),
                    [int(value) / 1e6 for value in numbers[2:7]],
                    strict=True,
                )
            )
            result["wall_ms"]["ticks_ge_50ms"] = int(numbers[-1])
        elif key == "context":
            result["stream_bytes"] = int(numbers[0])
        elif key in ("first", "load"):
            result[key + "_ms"] = int(numbers[0]) / 1e6
    if not {"stream_bytes", "first_ms", "load_ms", "wall_ms"} <= result.keys():
        raise ValueError("incomplete clock output")
    pred = np.fromfile(dst, dtype=">f4").reshape(-1, 53).astype("f")
    if (
        len(pred) != result["frames"]
        or np.any(pred[0, 50:])
        or not np.isfinite(pred).all()
    ):
        raise ValueError("invalid Rust observations")
    if (
        np.any((pred[:, 50] % 1) != 0)
        or np.any(abs(pred[:, 51:]) > [9, 14])
        or np.any((pred[:, 50] < 0) | (pred[:, 50] >= 128))
    ):
        raise ValueError("invalid controls")
    actions(pred)
    return pred, result


def synthetic(folder):
    """Transitions, exact repeats, a sparse pixel change, border and high contrast."""
    path = folder / "edge.rgb"
    rng = np.random.default_rng(20261229)
    with path.open("wb") as f:
        for colour in (
            [0, 0, 0],
            [255, 255, 255],
            [0, 255, 0],
            [255, 0, 0],
            [0, 0, 255],
        ):
            for _ in range(4):
                np.broadcast_to(np.asarray(colour, np.uint8), SHAPE).tofile(f)
        for i in range(10):
            rows = rng.integers(256, size=SHAPE, dtype=np.uint8)
            for shift in (-8, -3, 0, 0, 2, 4, 8):
                np.roll(rows, (i, shift), (0, 1)).tofile(f)
            for _ in range(2):
                rows[0, 0] ^= 255
                rows[-1, -1] ^= 255
                rows.tofile(f)
        for i in range(16):
            grid = (np.indices(SHAPE[:2]).sum(0) + i) % 3
            np.broadcast_to((grid[..., None] * 127).astype(np.uint8), SHAPE).tofile(f)
    return path


def yuv(raw):
    """Independent RGB reference using vectorized area sums and BT.601 coefficients."""

    def plane(data, coeff, rounding, bits, base):
        z = data @ np.array(coeff, dtype=np.int32)
        return (base + ((z + rounding) >> bits)).reshape(len(data), -1)

    source = np.memmap(raw, mode="r", dtype=np.uint8).reshape(-1, 72, 128, 3)
    result = np.empty((len(source), 3456), np.uint8)
    for i in range(0, len(source), 128):
        x = source[i : i + 128]
        a = x.reshape(-1, 36, 2, 64, 2, 3).sum((2, 4), dtype=np.int32)
        b = a.reshape(-1, 18, 2, 32, 2, 3).sum((2, 4), dtype=np.int32)

        result[i : i + len(x)] = np.column_stack(
            (
                plane(a, [66, 129, 25], 512, 10, 16),
                plane(b, [-38, -74, 112], 2048, 12, 128),
                plane(b, [112, -94, -18], 2048, 12, 128),
            )
        )
    return result


def reference(net, pixels, decision):
    hidden = []
    logits = []
    state = None

    def features(_model, _args, result):
        hidden.append(result[0][0].numpy())

    handle = net.memory.register_forward_hook(features)
    try:
        with torch.inference_mode():
            for i in range(0, len(pixels), 128):
                x = torch.from_numpy(pixels[None, i : i + 128])
                z, state = net(x, state)
                logits.append(z[0].numpy())
    finally:
        handle.remove()
    z = np.concatenate(logits)
    keys, angles = apply(*decode(z)[:2], decision)
    mask = keys[:, :7] @ (1 << np.arange(7)).astype("f")
    mask[0] = 0
    angles[0] = 0
    return np.concatenate(hidden), np.column_stack((z, mask, angles))


def max_gap(x, y):
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("incompatible or non-finite trace")
    return float(np.abs(x - y).max())


def parity(rust, target):
    if rust.shape != target.shape:
        raise ValueError("stream length mismatch")
    row = {
        "frames_different_keys": int(np.sum(rust[:, 50] != target[:, 50])),
        "logits_abs_max": max_gap(rust[:, :50], target[:, :50]),
        "pitch_yaw_abs_max_deg": max_gap(rust[:, 51:], target[:, 51:]),
        "f32_values_different_bits": int(
            np.sum(rust.view(np.uint32) != target.view(np.uint32))
        ),
    }
    if (
        row["frames_different_keys"]
        or max(row["logits_abs_max"], row["pitch_yaw_abs_max_deg"]) > 0.002
    ):
        raise AssertionError(row)
    return row


def activity(outputs):
    # Counts demonstrate simultaneous controls, not agreement with a player.
    keys = outputs[:, 50].astype(int)
    turn = np.abs(outputs[:, 52]) >= 0.75
    return {
        "forward": int(np.sum(keys & 1)),
        "jump": int(np.sum((keys & 16) > 0)),
        "horizontal_turn": int(np.sum(turn)),
        "forward_and_turn": int(np.sum(((keys & 1) > 0) & turn)),
        "forward_jump_and_turn": int(np.sum(((keys & 17) == 17) & turn)),
        "turn_threshold_deg": 0.75,
    }


def audit(folder, exe, raw, model, decision, core, run_lengths):
    trace = folder / "trace.bin"
    first, _ = drive(exe, raw, 0, core, trace)
    latent = np.fromfile(trace, dtype=">f4").reshape(-1, 356).astype("f")
    native, kernel_sha = kernel(folder)
    pixels = native(yuv(raw))
    inputs_gap = max_gap(latent[:, :244], pixels)
    hidden, target = reference(model, pixels, decision)
    hidden_gap = max_gap(latent[:, 244:], hidden)
    if inputs_gap > 0.000_01 or hidden_gap > 0.002:
        raise AssertionError((inputs_gap, hidden_gap))
    result = {
        "frames": len(first),
        "raw_sha256": digest(raw),
        "predictions_sha256": hashlib.sha256(first.astype(">f4").tobytes()).hexdigest(),
        "cpp_kernel": kernel_sha,
        "features_cpp_abs_max": inputs_gap,
        "hidden_torch_abs_max": hidden_gap,
        "torch": parity(first, target),
        "held_keys_and_look": activity(first),
        "rust_replay": [],
        "java_replay": [],
    }
    baseline = None
    for warmup in run_lengths:
        rust, clock = drive(exe, raw, warmup, core)
        java, stats = replay(folder, raw, "rgb", warmup, core)
        if not np.array_equal(first.view(np.uint32), rust.view(np.uint32)):
            raise AssertionError("Rust output changed between runs")
        if baseline is None:
            baseline = java
            result["java"] = parity(rust, java)
        elif not np.array_equal(baseline.view(np.uint32), java.view(np.uint32)):
            raise AssertionError("Java output changed between runs")
        result["rust_replay"].append(clock)
        result["java_replay"].append(stats)
    return result


def versions():
    version = subprocess.run(
        ["rustc", "-V"], check=True, capture_output=True, text=True
    ).stdout.strip()
    jvm = subprocess.run(
        ["java", "-version"], check=True, capture_output=True, text=True
    ).stderr.splitlines()[0]
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    return {
        "system": platform.system() + " " + platform.machine(),
        "cpu": cpu,
        "rustc": version,
        "jvm": jvm,
        "torch": torch.__version__,
        "numpy": np.__version__,
    }


def run(args, folder):
    if platform.machine().lower() not in {"amd64", "x86_64"}:
        raise ValueError("parity benchmark requires x86-64")
    if not 0 <= args.warm <= 40_000 or not 0 <= args.repeat <= 20:
        raise ValueError("warmup or repeat outside limits")
    torch.set_num_threads(1)
    npz, bundle, recipe = NPZ, BINARY, Path("reports/motion_v2_dev.json")
    if args.preset != "base":
        variant = Path("models/motion") / args.preset
        npz, bundle, recipe = (
            variant.with_suffix(ext) for ext in (".npz", ".bin", ".json")
        )
    model = load(npz)
    dev = json.loads(recipe.read_text())
    binary = bundle.read_bytes()
    if not (
        dev["part"] == "dev"
        and dev["weights"] == digest(npz)
        and dev["export"] == digest(bundle)
        and dump(model, dev["decision"]) == binary
    ):
        raise ValueError("bundled Rust/Java and PyTorch weights differ")
    exe = build(folder, bundle)
    compile_java(folder, binary)
    result = {
        "preset": args.preset,
        "platform": versions(),
        "affinity": args.core,
        "weights": dev["export"],
        "model_bytes": len(binary),
        "hashes": {
            p.resolve().relative_to(Path.cwd()).as_posix(): digest(p)
            for p in (
                SOURCE,
                DRIVER,
                CHECK,
                CONTROLLER,
                KERNEL,
                Path("bench/motion_java.py"),
                Path("shira/motion.py"),
                Path("bench/motion_rust.py"),
            )
        },
        "settings": "rustc -O -C target-cpu=x86-64, SSE2. JVM flags from bench.motion_java (AVX and SuperWord disabled). "
        "Single-threaded offline replay of packed 128x72 RGB. Timings cover conversion through simultaneous control outputs, "
        "excluding rendering, capture, control dispatch, disk, model load and process startup. Trace diagnostics collected separately.",
        "synthetic": audit(
            folder, exe, synthetic(folder), model, dev["decision"], args.core, [0]
        ),
    }
    if args.video or args.fetch:
        index = json.loads(Path("data/vpt_manifest.json").read_text())
        row = next(
            item for item in index if item["episode"] == CLIP and item["part"] == "dev"
        )
        raw = raw_rgb(row, folder, args.video)
        result["validation"] = {
            "episode": CLIP,
            "video_sha256": row["sha256"],
            **audit(
                folder,
                exe,
                raw,
                model,
                dev["decision"],
                args.core,
                [0] + [args.warm] * args.repeat,
            ),
        }
    return result


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--video", type=Path)
    mode.add_argument(
        "--fetch",
        action="store_true",
        help="fetch one pinned validation movie for RGB parity",
    )
    p.add_argument("--preset", choices=("base", "quiet", "control"), default="base")
    p.add_argument("--temp", type=Path)
    p.add_argument("--core", type=int)
    p.add_argument("--warm", type=int, default=2200)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with tempfile.TemporaryDirectory(dir=args.temp) as tmp:
        report = run(args, Path(tmp))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for k in ("synthetic", "validation"):
        if k in report:
            print(k, report[k]["java"], report[k]["torch"])
            for s in report[k]["rust_replay"]:
                print(s)


if __name__ == "__main__":
    main()
