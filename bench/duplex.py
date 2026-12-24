"""Packet replay. Never opens an audio device. Includes real speech over a reference signal."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from bench.hearing import read
from scripts.sound_data import ROOT
from shira.acoustic import COMMANDS, WORDS
from shira.duplex import BLOCK, Decoder, Front
from shira.hearing import Listener
from shira.language import clean


def load(path):
    x, rate = sf.read(path, dtype="float32")
    if rate != 16000:
        x = resample_poly(x, 16000, rate)
    level = max(0.01, float(np.abs(x).max()))
    return np.clip(x * 20000.0 / level, -32767, 32767).astype("<i2")


def onset(pcm):
    x = pcm[: len(pcm) // 160 * 160].reshape(-1, 160).astype(np.float64)
    v = np.mean(x**2, -1)
    idx = np.flatnonzero(v >= max(80.0**2, v.max() * 0.006))
    return int(idx[0] * 160) if len(idx) else 0


def replay():
    base = Path(".local/models")
    out = []
    queue = []
    times = []
    results = []
    frame = 0

    def record(obj):
        out.append((frame, obj))

    listener = Listener(base, 2, with_events=False)
    dec = Decoder(listener, record)
    entry = Front(base, Path("models"), record, queue.append, lambda *args: None)
    pool = np.concatenate(
        [
            read(p)
            for p in sorted(Path("assets/voice").glob("*.wav"))
            if p.stem not in ("pop", "swipe")
        ]
    )
    rng = np.random.default_rng(459)
    examples = sorted(
        f
        for f in Path("data/raw/speech/ru").glob("*/*.wav")
        if f.name[:10] in ("2023-06-23", "2023-06-26") and f.parent.name in COMMANDS
    )

    def run(x, ref, duration, kind, word=None):
        nonlocal frame
        entry.reset()
        queue.clear()
        out.clear()
        x = np.pad(x, (0, (-len(x)) % BLOCK))
        ref = np.pad(ref, (0, len(x) - len(ref)))
        for i in range(0, len(x), BLOCK):
            frame = (i + BLOCK) / 16
            t = time.perf_counter()
            entry.packet(
                x[i : i + BLOCK],
                ref[i : i + BLOCK],
                playing=kind in ("echo", "overlap"),
            )
            times.append(1000 * (time.perf_counter() - t))
        entry.end()
        first = next((t for t, e in out if e["event"] == "voicing"), None)
        fast = next((t for t, e in out if e["event"] == "stop"), None)
        text = None
        if kind in ("overlap", "noise", "echo") and first is not None:
            for item in queue:
                dec.consume(item)
            text = next(
                (
                    e.get("text", e.get("word"))
                    for _, e in out
                    if e["event"] in ("stop", "heard")
                ),
                None,
            )
        delay = None if first is None or duration is None else first - duration
        results.append(
            dict(
                kind=kind,
                trigger=first,
                fast=fast,
                delay=delay,
                truth=word,
                heard=clean(text or ""),
            )
        )

    for i, path in enumerate(examples):
        x = load(path)
        key = COMMANDS.index(path.parent.name)
        offset = 8000
        mic = np.pad(x, (offset, 16000))
        start = (offset + onset(x)) / 16
        run(mic, np.zeros_like(mic), start, "clean", WORDS[key])
        ref = rng.integers(0, len(pool) - len(mic))
        duration = rng.integers(200, 4001)
        far = pool[ref : ref + len(mic)]
        echo = np.pad(far.astype(np.float64), (duration, 0))[: len(mic)] * rng.uniform(
            0.12, 0.48
        )
        echo += rng.standard_normal(len(mic)) * 35
        run(np.clip(echo, -32767, 32767).astype("<i2"), far, None, "echo")
        run(
            np.clip(echo + mic, -32767, 32767).astype("<i2"),
            far,
            start,
            "overlap",
            WORDS[key],
        )
        if i % 20 == 0:
            print(i, "commands", flush=True)
    for path in sorted(ROOT.glob("5-*.wav")):
        x = np.pad(load(path), (4000, 15000))
        run(x, np.zeros_like(x), None, "noise")
    report = dict(
        frame_ms=32,
        front_p50=float(np.median(times)),
        front_p95=float(np.percentile(times, 95)),
        condition="32 ms packets, gain 0.12–0.48, single delayed playback copy 12.5–250 ms + Gaussian 35 PCM RMS, isolated Russian words, ESC-10 fold 5",
    )
    for k in ("clean", "echo", "overlap", "noise"):
        cases = [v for v in results if v["kind"] == k]
        ms = [r["delay"] for r in cases if r["delay"] is not None]
        details = dict(
            n=len(cases),
            triggers=sum(r["trigger"] is not None for r in cases),
            fast_stop=sum(r["fast"] is not None for r in cases),
            transcripts=sum(bool(r["heard"]) for r in cases),
        )
        if ms:
            details.update(
                delay_p50=float(np.median(ms)),
                delay_p95=float(np.percentile(ms, 95)),
                early=sum(float(m) < 0 for m in ms),
            )
        if k == "overlap":
            details["word_exact"] = sum(r["heard"] == r["truth"] for r in cases)
            details["by_keyword"] = {
                w: [
                    sum(r["heard"] == w for r in cases if r["truth"] == w),
                    sum(r["truth"] == w for r in cases),
                ]
                for w in WORDS[1:]
            }
        report[k] = details
    Path("reports/duplex.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    Path("runs/duplex.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    )
    print(report)


if __name__ == "__main__":
    replay()
