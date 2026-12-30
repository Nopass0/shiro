"""Export only the simulated client canvas and labelled two-channel test audio."""

from __future__ import annotations

import argparse
import bisect
import json
import math
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

from bench.race_report import stats

NAMES = (
    "tick",
    "sensitivity",
    "estimate",
    "goal",
    "gates",
    "jumps",
    "mask",
    "yaw",
    "pitch",
    "gusts",
    "knocks",
    "faults",
)


def validate(data):
    meta = data["optics"]
    rows = np.array(meta["rows"], dtype=float)
    moves = np.array(data["moves"], dtype=float)
    n = len(rows)
    if (
        tuple(meta["columns"]) != NAMES
        or rows.shape != (n, len(NAMES))
        or moves.shape != (n, 4)
        or not np.isfinite(rows).all()
        or not np.isfinite(moves).all()
        or not 1 <= n <= 460
    ):
        raise ValueError("telemetry")
    if (
        not np.array_equal(rows[:, 0], np.arange(1, n + 1))
        or rows[-1, 4] != data["last"][0]
    ):
        raise ValueError("tick order")
    target = {"half": 0.5, "double": 2.0}[meta["mode"]]
    changes = np.flatnonzero(np.diff(rows[:, 1]) != 0) + 1
    if len(changes) > 1 or (
        len(changes)
        and (
            not 52 <= changes[0] <= 76 or abs(rows[-1, 1] / rows[0, 1] - target) > 1e-5
        )
    ):
        raise ValueError("unexpected gain change")
    if not meta["adapt"] and not (rows[:, 2] == 1).all():
        raise ValueError("unexpected adaptation")
    if np.any((rows[:, 3] != 0) & (rows[:, 3] != 1)) or np.any(
        (rows[:, 6] < 0) | (rows[:, 6] > 63)
    ):
        raise ValueError("goal or keys")
    if np.any(abs(rows[:, 7]) > 14) or np.any(abs(rows[:, 8]) > 9):
        raise ValueError("mouse delta")
    counters = np.diff(rows[:, [4, 5, 9, 10, 11]], axis=0)
    if (counters < 0).any() or (counters > 1).any():
        raise ValueError("progress")
    orders = np.flatnonzero(np.diff(rows[:, 3]) != 0) + 1
    if len(orders) and any(
        q < 2 or rows[q - 1, 4] != 1 + rows[q - 2, 4] for q in orders
    ):
        raise ValueError("new target before crossing")
    both = (
        (np.diff(rows[:, 5], prepend=0) > 0)
        & ((rows[:, 6].astype(int) & 33) == 33)
        & (abs(rows[:, 7]) >= 1.0)
    )
    if both.sum() != meta["run_turn_takeoff"]:
        raise ValueError("wrong jump count")
    shift = int(changes[0]) if len(changes) else None
    after = rows[shift:] if shift is not None else rows[:0]
    agree = (abs(after[:, 2] / after[:, 1] - 1) <= 0.15).astype(int)
    stable = (
        np.flatnonzero(np.convolve(agree, np.ones(3, dtype=int), "valid") == 3)
        if len(agree) >= 3
        else []
    )
    first_ms = int(stable[0]) * 50 if len(stable) else None
    return {
        "mode": meta["mode"],
        "adaptive": meta["adapt"],
        "delay_ms": meta["delay_ms"],
        "ticks": n,
        "fresh": int(moves[:, 0].sum()),
        "onset_index": shift,
        "within15": int(agree.sum()),
        "post_switch_ticks": len(agree),
        "lock_ms": first_ms,
        "gates": int(rows[-1, 4]),
        "jumps": int(rows[-1, 5]),
        "faults": int(rows[-1, 11]),
        "gusts": int(rows[-1, 9]),
        "knocks": int(rows[-1, 10]),
        "simultaneous_takeoff_indices": np.flatnonzero(both).tolist(),
        "new_goal_indices": orders.tolist(),
        "activation_ms": stats(moves[:, 1]),
        "step_ms": stats(moves[:, 2]),
        "interval_ms": stats(moves[1:, 3]),
        "ui_gap_max_ms": data["max_ui_gap_ms"],
        "heard": data["heard"],
        "state": data["frames"][-1]["state"],
    }


def clip(folder, out, data, binary):
    audio = folder / "session.wav"
    count = data["length_ms"]
    if not 1 <= count <= 18000:
        raise ValueError("duration")
    with wave.open(str(audio), "rb") as stream:
        if (
            stream.getframerate(),
            stream.getnchannels(),
            stream.getsampwidth(),
            stream.getnframes(),
        ) != (48000, 2, 2, 48 * count):
            raise ValueError("audio format")
    captures = {
        int(p.stem[1:]): p for p in folder.glob("f[0-9][0-9][0-9][0-9][0-9][0-9].png")
    }
    times = sorted(captures)
    if (
        not times
        or times[0] != 0
        or times[-1] > count + 50
        or (set(times) - {0}) - {f["ms"] for f in data["frames"]}
    ):
        raise ValueError("unverified frame times")
    start = b"\x89PNG\r\n\x1a\n"
    framecount = math.ceil(count / 50)
    command = [
        binary,
        "-nostdin",
        "-nostats",
        "-v",
        "error",
        "-n",
        "-threads",
        "1",
        "-f",
        "image2pipe",
        "-framerate",
        "20",
        "-c:v",
        "png",
        "-i",
        "-",
        "-i",
        str(audio),
        "-af",
        "pan=stereo|c0=0.88*c0+0.57*c1|c1=0.68*c0+0.82*c1",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-b:v",
        "3000k",
        "-maxrate",
        "5000k",
        "-bufsize",
        "6000k",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-movflags",
        "+faststart",
        "-t",
        str(count / 1000),
        str(out / "review.mp4"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        assert proc.stdin
        with proc.stdin:
            for j in range(framecount):
                stamp = times[bisect.bisect_right(times, j * 50) - 1]
                payload = captures[stamp].read_bytes()
                if (
                    len(payload) > 5_000_000
                    or not payload.startswith(start)
                    or int.from_bytes(payload[16:20], "big") != 1184
                    or int.from_bytes(payload[20:24], "big") != 838
                ):
                    raise ValueError("wrong canvas")
                proc.stdin.write(payload)
        if proc.wait(timeout=180):
            raise RuntimeError("clip export")
    selected = set()
    for stage in (0, 3250, 5500, 8800, max(0, count - 200)):
        t = times[bisect.bisect_right(times, stage) - 1]
        selected.add(t)
        shutil.copyfile(captures[t], out / captures[t].name)
    shutil.copyfile(audio, out / "session.wav")
    return {
        "frames": framecount,
        "sample_ms": 50,
        "available_frames": len(captures),
        "largest_capture_gap_ms": max(np.diff(times).astype(int).tolist(), default=0),
        "still_ms": sorted(selected),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--ffmpeg")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if not args.ffmpeg:
        import imageio_ffmpeg

        args.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    data = json.loads((args.folder / "result.json").read_bytes())
    result = validate(data)
    result["video"] = clip(args.folder, args.out, data, args.ffmpeg)
    with (args.out / "summary.json").open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if sum(p.stat().st_size for p in args.out.iterdir()) > 20 * 1024**2:
        raise ValueError("unexpected video size")
    print(result)
    if (
        result["onset_index"] is None
        or not result["heard"]
        or data["warning"]
        or result["fresh"] < 1
        or not data["parallel"]
    ):
        raise ValueError("missing live observations")


if __name__ == "__main__":
    main()
