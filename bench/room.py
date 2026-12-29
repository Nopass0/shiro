"""Test an interruptible desktop speaker in simulated rooms using held-out words.

Only authored Shiro syntheses are used as playback. No physical recording is
made. External WAV files remain local. References use the Rust player's
two samples for every three source samples at 24 -> 16 kHz.
"""

from __future__ import annotations

import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np

from shira.acoustic import COMMANDS, WORDS
from shira.duplex import BLOCK, Decoder, Front
from shira.hearing import Listener
from shira.language import clean


def pcm(path):
    with wave.open(str(path), "rb") as fp:
        if (
            fp.getnchannels() != 1
            or fp.getsampwidth() != 2
            or fp.getnframes() > 24_000 * 60
        ):
            raise ValueError("mono 16-bit speech expected")
        rate = fp.getframerate()
        x = np.frombuffer(fp.readframes(fp.getnframes()), "<i2")
    if rate == 16000:
        return x
    if rate != 24000:
        raise ValueError("expected 16 or 24 kHz")
    a, b, c = x[: len(x) // 3 * 3].astype(np.float32).reshape(-1, 3).T
    return (
        np.round(np.column_stack(((2 * a + b) / 3, (b + 2 * c) / 3)))
        .astype("<i2")
        .ravel()
    )


def onset(x):
    levels = np.square(
        x[: len(x) // 160 * 160].reshape(-1, 160).astype(np.float64)
    ).mean(1)
    positive = np.flatnonzero(levels >= max(80.0**2, levels.max() * 0.006))
    if not len(positive):
        raise ValueError("empty command")
    return int(positive[0] * 160)


def scenarios(reference, part):
    # June 23 and 26 were never used to fit command weights. Here we use one
    # group to develop the room filter and lock the other for a transfer check.
    dates = ("2023-06-23", "2023-06-26")
    paths = sorted(
        f
        for f in Path("data/raw/speech/ru").glob("*/*.wav")
        if f.parent.name in COMMANDS[1:] and f.name[:10] in dates
    )
    if len(paths) != 139:
        raise ValueError("run scripts.sound_data.commands before the replay")
    refs = sorted(reference.glob("*.wav"))
    if len(refs) != 20:
        raise ValueError("expected exactly the twenty bench.playout waveforms")
    playback = np.concatenate([pcm(path) for path in refs])
    rng = np.random.default_rng(492711 if part == "dev" else 902756)
    trials = []
    for idx, path in enumerate(paths):
        if (idx % 2 == 0) != (part == "dev"):
            continue
        x = pcm(path)
        pre = int(rng.integers(9800, 23000))
        post = 12288
        pad = -(pre + len(x) + post) % BLOCK
        length = pre + len(x) + post + pad
        pos = rng.integers(0, len(playback) - length)
        ref = playback[pos : pos + length]
        level = rng.uniform(4500, 18500) / max(
            100.0, float(np.max(np.abs(x.astype("f"))))
        )
        voice = np.pad(x.astype("f") * level, (pre, post + pad))
        expected = WORDS[COMMANDS.index(path.parent.name)]
        trials.append((idx, expected, ref, voice, (onset(x) + pre) / 16.0))
    return trials


def echoes(ref, kind, idx, part):
    """Integer delay, wall reflections and fractional drift. No future reference."""
    rng = np.random.default_rng(idx * 1007 + (720 if part == "dev" else 9908))
    m = np.arange(len(ref))
    shift = int(rng.integers(200, 3750))
    level = float(rng.uniform(0.22, 0.65))
    noise = rng.standard_normal(len(ref)) * float(rng.uniform(16, 65))
    if kind == "dry":
        return noise
    if kind == "single":
        return noise + level * np.pad(ref, (shift, 0))[: len(ref)]
    q = m - shift
    if kind == "drift":
        q = q - rng.uniform(0.1, 0.9) - m * rng.uniform(-0.00012, 0.00012)
    elif kind != "room":
        raise ValueError("unknown environment")
    d1 = rng.integers(47, 185)
    d2 = rng.integers(d1 + 35, 556)
    mix = np.interp(q, m, ref, left=0)
    mix += rng.uniform(0.22, 0.47) * np.interp(q - d1, m, ref, left=0)
    mix -= rng.uniform(0.085, 0.24) * np.interp(q - d2, m, ref, left=0)
    if kind == "drift":
        mix += 0.19 * np.interp(q - 2, m, ref, left=0)
    return noise + level * mix


def evaluate(trials, part, kinds, *, transcribe, base, models, original):
    metrics = {}
    messages = []
    jobs = []
    frame = 0

    def record(packet):
        messages.append((frame, packet))

    front = Front(base, models, record, jobs.append, lambda *_: None)
    if original:
        from bench.echo_reference import Echo

        front.echo = Echo()
    dec = Decoder(Listener(base, 1, with_events=False), record) if transcribe else None
    for kind in kinds:
        rows = []
        elapsed = []
        for idx, word, ref, voice, start in trials:
            env = echoes(ref, kind, idx, part)
            for with_voice in [True] if kind == "dry" else [False, True]:
                front.reset()
                messages.clear()
                jobs.clear()
                x = np.clip(env + voice if with_voice else env, -32768, 32767).astype(
                    "<i2"
                )
                for a in range(0, len(x), BLOCK):
                    frame = (a + BLOCK) / 16.0
                    t = time.perf_counter()
                    front.packet(x[a : a + BLOCK], ref[a : a + BLOCK], playing=True)
                    elapsed.append((time.perf_counter() - t) * 1000)
                front.end()
                first = next((t for t, e in messages if e["event"] == "voicing"), None)
                if dec is not None and first is not None:
                    for job in jobs:
                        dec.consume(job)
                code = next(
                    (
                        obj.get("word", obj.get("text"))
                        for _, obj in messages
                        if obj["event"] in ("stop", "heard")
                    ),
                    "",
                )
                rows.append(
                    {
                        "clip": idx,
                        "voice": with_voice,
                        "expected": word if with_voice else "",
                        "delay": None if first is None else first - start,
                        "first": first,
                        "recognized": clean(code or ""),
                        "stop": any(obj["event"] == "stop" for _, obj in messages),
                    }
                )
        true = [r for r in rows if r["voice"]]
        false = [r for r in rows if not r["voice"]]
        # A trigger over 100 ms before the annotated word is not a useful hit.
        times = [
            r["delay"] for r in true if r["delay"] is not None and r["delay"] >= -100
        ]
        before = sum(r["delay"] is not None and r["delay"] < -100 for r in true)
        metrics[kind] = {
            "examples": len(true),
            "controls": len(false),
            "echo_triggers": sum(r["first"] is not None for r in false),
            "false_stop": sum(r["stop"] for r in rows if r["expected"] != "стой"),
            "observed": len(times),
            "early": before,
            "missed": len(true) - len(times) - before,
            "delay": np.round(np.percentile(times, [50, 95]), 2).tolist()
            if times
            else [],
            "packet_ms": np.round(np.percentile(elapsed, [50, 95, 99]), 4).tolist(),
            "exact": sum(r["recognized"] == r["expected"] for r in true)
            if transcribe
            else None,
            "stop": sum(r["stop"] for r in true if r["expected"] == "стой"),
            "stop_examples": sum(r["expected"] == "стой" for r in true),
            "rows": rows,
        }
        print(
            part,
            kind,
            {k: v for k, v in metrics[kind].items() if k != "rows"},
            flush=True,
        )
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part", choices=("dev", "transfer"), default="dev")
    p.add_argument("--kinds", nargs="+", default=["dry", "single", "room", "drift"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--original", action="store_true")
    p.add_argument("--transcribe", action="store_true")
    a = p.parse_args()
    trial_list = scenarios(a.reference, a.part)[: a.limit]
    results = evaluate(
        trial_list,
        a.part,
        a.kinds,
        transcribe=a.transcribe,
        base=a.base,
        models=a.models,
        original=a.original,
    )
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
