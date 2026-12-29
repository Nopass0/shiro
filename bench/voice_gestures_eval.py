"""Render all explicit gesture commands through DesktopVoice and Vocos.

No source recording is loaded. The listen files add 260 ms of tail silence for
audio players. All measurements and cancellation tests use raw stream output.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bench.voice_clock import BASE, digest
from shira.mel_gestures import COMMANDS, Gestures
from shira.mel_sampler import DesktopVoice

MODES = {
    "plain": {},
    "joy": {"style": "joy", "rate": 1.10, "tone": 0.3, "variant": 805},
    "flat": {"style": "serious", "rate": 0.90, "tone": -0.45, "variant": 99},
    "surprise": {"style": "playful", "rate": 1.15, "tone": 0.5, "variant": 101},
}


def active_peaks(x):
    """Median dominant frequency on loud frames with a whistle."""
    frames = np.lib.stride_tricks.sliding_window_view(x, 1024)[::256]
    power = np.mean(frames**2, axis=1)
    frames = frames[power >= power.max() * 0.09]
    spec = np.abs(np.fft.rfft(frames * np.hanning(1024), n=4096))
    return round(float(np.median(np.argmax(spec[:, 26:342], 1) + 26) * 24000 / 4096), 1)


def click_count(x):
    """Count strong attacks that are at least 80 ms apart."""
    power = np.mean(x.reshape(-1, 256) ** 2, axis=1)
    peaks = np.flatnonzero(power >= power.max() * 0.02)
    return int(len(peaks) > 0) + int(np.sum(np.diff(peaks) >= 8))


def check(voice, name, opts, folder=None):
    start = time.perf_counter_ns()
    cpu = time.thread_time_ns()
    stream = voice.gesture(name, **opts)
    first = next(stream)
    initial_cpu = time.thread_time_ns() - cpu
    initial = time.perf_counter_ns() - start
    data = np.concatenate((first, *stream))
    cpu_ns = time.thread_time_ns() - cpu
    elapsed = time.perf_counter_ns() - start

    # Re-render with the opposite first block size.
    voice.fast_cpu = not voice.fast_cpu
    try:
        again = np.concatenate(list(voice.gesture(name, **opts)))
    finally:
        voice.fast_cpu = not voice.fast_cpu
    delta = int(np.max(np.abs(data.astype("i4") - again.astype("i4"))))
    pcm = data.astype("f") / 32768
    seconds = len(data) / voice.sample_rate
    peak = float(np.max(np.abs(pcm)))
    if data[0] or data[-1] or not 0.02 < peak < 0.98 or delta > 2:
        raise ValueError((name, data[0], data[-1], peak, delta))
    if folder is not None:
        import soundfile as sf

        sf.write(folder, np.pad(data, (0, 6240)), voice.sample_rate)
    row = {
        "samples": len(data),
        "seconds": round(seconds, 4),
        "first_ms": round(initial / 1e6, 3),
        "first_cpu_ms": round(initial_cpu / 1e6, 3),
        "rtf": round(elapsed / 1e9 / seconds, 5),
        "cpu_rtf": round(cpu_ns / 1e9 / seconds, 5),
        "rms_dbfs": round(float(10 * np.log10(np.mean(pcm**2))), 2),
        "peak": round(peak, 5),
        "block_error_pcm16": delta,
    }
    if name.startswith("whistle"):
        row["ridge_hz"] = active_peaks(pcm)
    if name == "warble":
        row["turns"] = reversals(pcm)
        if row["turns"] < 2:
            raise ValueError("missing whistle inflections")
    if name == "clicks":
        row["attacks"] = click_count(pcm)
        if row["attacks"] != 2:
            raise ValueError("missing double click")
    return row


def reversals(x):
    """Count turns on a loud ridge with 90 Hz hysteresis."""
    frames = np.lib.stride_tricks.sliding_window_view(x, 1024)[::256]
    power = np.mean(frames**2, axis=1)
    stable = frames[power >= power.max() * 0.045]
    if len(stable) < 5:
        return 0
    spec = np.abs(np.fft.rfft(stable * np.hanning(1024), n=4096))
    ridge = (np.argmax(spec[:, 55:257], axis=1) + 55) * (24000 / 4096)
    clean = np.median(np.lib.stride_tricks.sliding_window_view(ridge, 5), axis=1)
    pivot = clean[0]
    direction = turns = 0
    for p in clean[1:]:
        if not direction and abs(p - pivot) >= 90:
            direction = 1 if p > pivot else -1
            pivot = p
        elif (p - pivot) * direction > 0:
            pivot = p
        elif (p - pivot) * direction < -90:
            turns += 1
            direction *= -1
            pivot = p
    return turns


def cancellation(voice):
    done = False
    stream = voice.gesture("whistle", cancel=lambda: done)
    first = next(stream)
    done = True
    if list(stream) or list(voice.gesture("whistle", cancel=lambda: True)):
        raise ValueError("gesture cancellation failed")
    return {"generated_samples": len(first), "samples_after_cancel": 0}


def run(args):
    voice = DesktopVoice(args.base, threads=1, calibrated=False)
    voice.gestures = Gestures.load(args.profile, voice.identity)
    if not voice.gestures:
        raise ValueError("graph and gesture profile mismatch")
    if args.listen:
        args.listen.mkdir(parents=True, exist_ok=True)
    rows = {}
    cancel = cancellation(voice)
    for mode, opts in MODES.items():
        for name in COMMANDS:
            key = f"{name}-{mode}"
            file = args.listen / (key + ".wav") if args.listen else None
            rows[key] = check(voice, name, opts, file)
        if (
            rows[f"whistle_low-{mode}"]["ridge_hz"]
            >= rows[f"whistle-{mode}"]["ridge_hz"]
        ):
            raise ValueError("missing low whistle")
    stats = {}
    for field in (
        "first_ms",
        "first_cpu_ms",
        "rtf",
        "cpu_rtf",
        "peak",
        "block_error_pcm16",
    ):
        values = [r[field] for r in rows.values()]
        stats[field] = [
            round(float(x), 5) for x in np.percentile(values, [50, 95, 100])
        ]
    out = {
        "source": voice.identity,
        "profile": digest(args.profile),
        "commands": len(COMMANDS),
        "configurations": MODES,
        "sample_rate": voice.sample_rate,
        "ort_threads": 1,
        "cpu_has_avx2": voice.fast_cpu,
        "cancel": cancel,
        "scope": "Warm Python synthesis. No IPC, queueing or audio hardware. Time to first returned PCM. CPU fields refer to caller thread only.",
        "p50_p95_max": stats,
        "rows": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(out, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
    print(stats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--profile", type=Path, default=Path("models/voice_gestures.npz"))
    p.add_argument(
        "--report", type=Path, default=Path("reports/voice_gestures_eval.json")
    )
    p.add_argument("--listen", type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
