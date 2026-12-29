"""Compare lossless packets over the local NDJSON pipe on synthetic editor content.

The parent generates packets before timing, excluding host encoding. A warm
recognition on a changed stream measures IPC plus OCR. An immediate repeat
on an unchanged stream allows OCR reuse. No profile, device or input API.
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


@contextmanager
def ephemeral(root, wine):
    portable = root is not None
    command = (
        ["wine", "runtime/python.exe"]
        if wine
        else [
            str((root / "runtime/python.exe").absolute())
            if portable
            else sys.executable
        ]
    )
    command.extend(["-X", "utf8", "-B", "-u", "-m", "shira.worker", "--ephemeral"])
    if portable:
        command += ["--base", "base", "--models", "models", "--gguf", "gguf"]
    env = os.environ.copy()
    for name in ("RUNPOD_API_KEY", "PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = "1"
    with subprocess.Popen(
        command, cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as worker:

        def receive(event):
            while line := worker.stdout.readline():
                result = json.loads(line)
                if result["event"] == event:
                    return result
                if result["event"] == "error":
                    break
            raise RuntimeError("worker unavailable")

        try:
            assert not receive("ready")["persistent"]
            yield worker, receive
        finally:
            if worker.poll() is None:
                worker.stdin.write(b'{"cmd":"quit"}\n')
                worker.stdin.flush()
                worker.wait(timeout=20)
    assert worker.returncode == 0


@contextmanager
def encoder():
    with tempfile.TemporaryDirectory() as d:
        exe = str(Path(d) / "probe.exe")
        subprocess.run(
            [
                "rustc",
                "--edition",
                "2021",
                "-O",
                "-C",
                "target-cpu=x86-64",
                "bench/window_runs.rs",
                "-o",
                exe,
            ],
            check=True,
        )

        def encode(rgb):
            result = subprocess.run(
                [exe], input=rgb.tobytes(), stdout=subprocess.PIPE, check=True
            )
            ns = int.from_bytes(result.stdout[:8], "little")
            return ns / 1e6, result.stdout[8:]

        yield encode


def audit():
    """No external storage or worker, and no prompts supplied to the encoder."""
    from bench.window_real import frames
    from shira.camera import unpack

    report = {}
    with encoder() as encode:
        for dataset in ("screenspot", "windesk"):
            sizes, elapsed, decode = [], [], []
            for bgr, _ in frames(dataset):
                h, w = bgr.shape[:2]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                ms, runs = encode(rgb)
                sizes.append((rgb.size, len(runs) or rgb.size))
                elapsed.append(ms)
                if not runs:
                    continue
                msg = {"width": w, "height": h, "op": "watch", "hint": True}
                packets = [
                    msg | {k: base64.b64encode(v).decode("ascii")}
                    for k, v in [("rgb", rgb), ("runs", runs)]
                ]
                samples = []
                for i in range(4):
                    pair = []
                    for packet in packets[:: (-1 if i % 2 else 1)]:
                        t = perf_counter()
                        recovered = unpack(packet, display=True)
                        pair.append((perf_counter() - t) * 1000)
                        assert np.array_equal(recovered, bgr)
                    samples.append(pair[::-1] if i % 2 else pair)
                decode.append(np.median(samples, axis=0))
            report[dataset] = {
                "frames": len(elapsed),
                "accepted": len(decode),
                "raw_and_wire_bytes": np.sum(sizes, axis=0).tolist(),
                "encode_ms_p50_p95": np.percentile(elapsed, [50, 95]).round(3).tolist(),
                "accepted_decode_rgb_runs_ms_p50_p95": np.percentile(
                    decode, [50, 95], axis=0
                )
                .round(3)
                .tolist(),
            }
    return report


def measure(root, wine, rounds, color=False):
    cv2.setNumThreads(1)
    if color:
        f = cv2.imread("data/window-row/wordpad-fresh-2.png")
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        with encoder() as encode:
            _, compact = encode(rgb)
        alternate, target, x, y = "runs", "Invoice 67056", 54, 606
    else:
        f = cv2.imread("data/window-row/delivery.png")
        assert np.all(f == f[:, :, :1])
        rgb, compact = f, f[:, :, 0].copy()
        alternate, target, x, y = "gray", "Резерв 54528", 64, 307
    payload = {
        k: base64.b64encode(v).decode("ascii")
        for k, v in [("rgb", rgb), (alternate, compact)]
    }
    assert payload[alternate]
    times = {}
    seq = 1 << 63
    with ephemeral(root, wine) as (worker, receive):
        for j in range(rounds + 1):
            for k in (alternate, "rgb") if j % 2 else ("rgb", alternate):
                query = {
                    "cmd": "camera",
                    "op": "watch",
                    "hint": True,
                    "repeat": True,
                    "stream": seq,
                    "target": f"На форме строка «{target}»",
                    "width": f.shape[1],
                    "height": f.shape[0],
                }
                query[k] = payload[k]
                for phase in ("fresh", "repeat"):
                    seq += 1
                    msg = json.dumps(query | {"seq": seq}).encode("ascii") + b"\n"
                    start = perf_counter()
                    worker.stdin.write(msg)
                    worker.stdin.flush()
                    result = receive("camera")
                    ms = (perf_counter() - start) * 1000
                    assert result["seq"] == seq and result["source"] == "list-row"
                    assert (
                        result["found"] and not result["safe"] and not result["unique"]
                    )
                    l, t, r, b = result["bbox"]
                    assert (
                        l * f.shape[1] <= x < r * f.shape[1]
                        and t * f.shape[0] <= y < b * f.shape[0]
                    )
                    if j:
                        times.setdefault(k + "_" + phase, []).append((ms, result["ms"]))
    return {
        "rounds": rounds,
        "wire_bytes": {k: len(v) for k, v in payload.items()},
        "ms": {
            k: {
                "median": np.round(np.median(v, axis=0), 2).tolist(),
                "p95": np.round(np.percentile(v, 95, axis=0), 2).tolist(),
            }
            for k, v in times.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable", type=Path)
    parser.add_argument("--wine", action="store_true")
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--color", action="store_true")
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.wine and not args.portable or not 2 <= args.rounds <= 100:
        parser.error("Use 2–100 rounds and --portable for Wine")
    result = (
        audit()
        if args.archive
        else measure(args.portable, args.wine, args.rounds, args.color)
    )
    print(json.dumps(result, indent=2))
