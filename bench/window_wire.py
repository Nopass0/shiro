"""Measure both packet formats over the local NDJSON pipe using one public test table.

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
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


def measure(root, wine, rounds):
    cv2.setNumThreads(1)
    f = cv2.imread("data/window-row/delivery.png")
    assert np.all(f == f[:, :, :1])
    payload = {
        k: base64.b64encode(v).decode("ascii")
        for k, v in [("rgb", f), ("gray", f[:, :, 0].copy())]
    }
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
    times = {}
    seq = 1 << 63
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
            for j in range(rounds + 1):
                for k in ("gray", "rgb") if j % 2 else ("rgb", "gray"):
                    query = {
                        "cmd": "camera",
                        "op": "watch",
                        "hint": True,
                        "repeat": True,
                        "stream": seq,
                        "target": "На форме строка «Резерв 54528»",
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
                            result["found"]
                            and not result["safe"]
                            and not result["unique"]
                        )
                        l, t, r, b = result["bbox"]
                        assert (
                            l * f.shape[1] <= 64 < r * f.shape[1]
                            and t * f.shape[0] <= 307 < b * f.shape[0]
                        )
                        if j:
                            times.setdefault(k + "_" + phase, []).append(
                                (ms, result["ms"])
                            )
        finally:
            if worker.poll() is None:
                worker.stdin.write(b'{"cmd":"quit"}\n')
                worker.stdin.flush()
                worker.wait(timeout=20)
    assert worker.returncode == 0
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
    args = parser.parse_args()
    if args.wine and not args.portable or not 2 <= args.rounds <= 100:
        parser.error("Use 2–100 rounds and --portable for Wine")
    print(json.dumps(measure(args.portable, args.wine, args.rounds), indent=2))
