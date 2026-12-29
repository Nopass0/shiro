"""Paired timing and PCM accuracy for the desktop speech block policy.

A slower clock simulation stretches compute only, never audio or PCM samples.
It cannot establish performance on a specific legacy processor.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bench.voice_challenge import CHALLENGE
from bench.voice_clock import BASE, digest
from shira.mel_profile import VoiceProfile
from shira.mel_sampler import DesktopVoice

CASES = tuple(CHALLENGE[i] for i in (0, 5, 8, 11, 17, 22, 23, 25, 31, 33)) + (
    ("neutral", "Открою папку и выберу нужный файл."),
    ("playful", "А где наш последний кусочек?"),
)
POLICIES = (
    (24, 64, 64),
    (24, 96, 96),
    (24, 64, 112),
    (40, 56, 56),
    (40, 56, 96),
    (64, 64, 64),
    (64, 64, 96),
)
SLOWDOWN = (1, 2, 3, 4)


def measure(voice, style, text, policy):
    first, second, tail = policy
    synth = voice.synth
    original = synth._emit

    def render(*args):
        synth.first, synth.batch = first, second
        synth.settings["tail_batch"] = tail
        yield from original(*args)

    # Temporarily force the chosen queue sizes on this isolated test voice.
    # All conditioning, flow, rendering and PCM processing remain unchanged.
    synth._emit = render
    chunks, cpu, wall = [], [], []
    try:
        c = time.process_time()
        t = time.perf_counter()
        for x in voice.stream(text, mode=style):
            cpu.append((time.process_time() - c) * 1000)
            wall.append((time.perf_counter() - t) * 1000)
            chunks.append(x)
    finally:
        synth._emit = original

    data = np.concatenate(chunks)
    ms = len(data) / 24
    offsets = np.r_[0, np.cumsum([len(t) for t in chunks])[:-1]] / 24
    # A playback clock starts immediately when block 1 is emitted.
    # Offset minus time-to-ready is its slack before a playback underrun.
    slack = [
        float(np.min(offsets[1:] - (np.asarray(cpu[1:]) - cpu[0]) * k))
        for k in SLOWDOWN
    ]
    return data, {
        "first_ms": round(wall[0], 3),
        "cpu_first_ms": round(cpu[0], 3),
        "cpu_rtf": round(cpu[-1] / ms, 5),
        "rtf": round(wall[-1] / ms, 5),
        "slack_ms": np.round(slack, 2).tolist(),
    }


def run(args):
    voice = DesktopVoice(args.base, threads=1, calibrated=False)
    voice.profile = VoiceProfile.load(args.profile, voice.identity)
    if voice.profile is None:
        raise ValueError("incorrect voice calibration")
    if args.repeats <= 0:
        raise ValueError("expected positive repeat count")
    list(voice.stream("Так.", mode="neutral"))
    results = {p: [] for p in POLICIES}
    for n in range(args.repeats):
        for j, (style, text) in enumerate(CASES):
            records = []
            skip = (j + n) % len(POLICIES)
            order = POLICIES[skip:] + POLICIES[:skip]
            for policy in order:
                x, stats = measure(voice, style, text, policy)
                records.append((policy, x, stats))
            ref = next(x for p, x, _ in records if p == POLICIES[0])
            for policy, x, stats in records:
                diff = x.astype("f") - ref
                stats.update(
                    max_pcm_difference=int(np.abs(diff).max()),
                    rms_lsb=round(float(np.sqrt(np.mean(diff**2))), 5),
                )
                results[policy].append(stats)
            print(n, j, flush=True)
    summary = {}
    for p, v in results.items():
        summary["-".join(map(str, p))] = {
            "trials": len(v),
            "p50_p95": {
                k: np.percentile([r[k] for r in v], [50, 95]).round(5).tolist()
                for k in ("first_ms", "cpu_first_ms", "cpu_rtf", "rtf")
            },
            "max_pcm_difference": max(r["max_pcm_difference"] for r in v),
            "worst_rms_lsb": max(r["rms_lsb"] for r in v),
            "worst_slack_ms": np.min([r["slack_ms"] for r in v], axis=0).tolist(),
            "negative_slack_count": (np.asarray([r["slack_ms"] for r in v]) < 0)
            .sum(0)
            .tolist(),
        }
    report = {
        "scope": "One CPU thread. Compare fixed first/second/later hop counts, identical prompts, graph, seed and controls, rotated order. Peak PCM difference vs 24-64-64 is measured in int16 units. Negative slack simulates the next block arriving late after the first one. It scales CPU time only. Not a measurement of old hardware.",
        "checkpoint": voice.identity,
        "profile": digest(args.profile),
        "cases": CASES,
        "repeats": args.repeats,
        "cpu_time_multipliers": SLOWDOWN,
        "summary": summary,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--profile", type=Path, default=Path("models/voice_profile.npz"))
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--report", type=Path, required=True)
    run(p.parse_args())
