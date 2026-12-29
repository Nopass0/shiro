"""Train a reversible voice-overlap detector. Its target is near-end speech.

Use CC BY files only. A distant loudspeaker is simulated using other, disjoint
FLEURS recordings as its input. No user PCM or generated speech required.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

from bench.duplex import load, onset
from bench.fleurs import recordings
from bench.room import echoes
from scripts.sound_data import ROOT
from shira.acoustic import COMMANDS, Activity
from shira.anticipate import History
from shira.duplex import BLOCK, SILENCE
from shira.room import Paths

CACHE = Path("data/cache/overlap.npz")
DAY = ("2023-08-26", "2023-08-27", "2023-08-17", "2023-08-21", "2023-08-15")
ENV = ("dry", "single", "room", "drift")


def sources():
    distant = [[], [], []]
    near = []
    for i, (_, _, samples) in enumerate(recordings()):
        split = 2 if i % 8 == 0 else 1 if i % 8 == 1 else 0
        if len(distant[split]) < 10:
            distant[split].append(samples)
        else:
            near.append((split, "sentence", samples[: 16000 * 2]))
    for f in sorted(Path("data/raw/speech/ru").glob("*/*.wav")):
        day = f.name[:10]
        split = 2 if day in ("2023-06-23", "2023-06-26") else 1 if day in DAY else 0
        kind = "command" if f.parent.name in COMMANDS else "word"
        near.append((split, kind, load(f)))
    for f in sorted(ROOT.glob("*.wav")):
        near.append((max(0, int(f.name[0]) - 3), "ambient", load(f)))
    if len(near) < 2000 or any(len(rows) < 10 for rows in distant):
        raise ValueError("fetch all three source datasets")
    # Reject exact repeated waveforms even when assigned different names.
    seen = {hashlib.sha256(x.tobytes()).digest() for rows in distant for x in rows}
    keep = []
    for row in near:
        digest = hashlib.sha256(row[2].tobytes()).digest()
        if digest not in seen:
            seen.add(digest)
            keep.append(row)
    return [np.concatenate(s) for s in distant], keep


def scenarios():
    refs, near = sources()
    for i, (split, kind, signal) in enumerate(near):
        rng = np.random.default_rng(732974 + i)
        ref = refs[split]
        # Each source has two views, one with clear audio, one in a room.
        # Split repeated samples and their views together.
        for j in range(2):
            idx = i * 2 + j
            env = ENV[0 if not j else int(rng.integers(1, 4))]
            pre = int(rng.integers(6800, 20700))
            level = rng.uniform(1800, 21500) / max(
                100.0, float(np.max(np.abs(signal.astype("f"))))
            )
            tail = 9216
            stop = pre + len(signal) + tail
            n = stop + (-stop % BLOCK)
            pos = rng.integers(0, len(ref) - n)
            play = ref[pos : pos + n]
            local = np.pad(level * signal.astype("f"), (pre, n - pre - len(signal)))
            mic = np.clip(echoes(play, env, idx, "dev") + local, -32768, 32767)
            start = -1 if kind == "ambient" else pre + onset(signal)
            yield i, split, kind, env, start, mic.astype("<i2"), play
    # Also include longer clips with only far-end speech and background.
    for i in range(450):
        split = [0, 0, 0, 1, 2][i % 5]
        ref = refs[split]
        rng = np.random.default_rng(170220 + i)
        n = 88 * BLOCK
        pos = rng.integers(0, len(ref) - n)
        play = ref[pos : pos + n]
        env = ENV[1 + (i // 5) % 3]
        idx = 10000 + i
        mic = np.clip(echoes(play, env, idx, "dev"), -32768, 32767)
        yield idx, split, "far", env, -1, mic.astype("<i2"), play


def extract(vad, mic, ref):
    vad.reset()
    history, echo = History(), Paths()
    count, ttl, first = 0, 0, -1
    rows = []
    for i, (x, r) in enumerate(zip(mic.reshape(-1, BLOCK), ref.reshape(-1, BLOCK))):
        clean, reflected, score = echo.filter(x, r)
        ttl = 4 if reflected else max(0, ttl - 1)
        prob = vad.probability(SILENCE if reflected else clean)
        if reflected:
            prob = 0.0
        rows.append(history.push(clean, prob, reflected, ttl, score, r).copy())
        count = count + 1 if prob > 0.58 else 0
        if count >= (4 if ttl else 3) and first == -1:
            first = i
            # The early detector is bypassed once regular VAD confirms.
            break
    return rows, first


def prepare(args):
    t = time.perf_counter()
    vad = Activity(args.base / "vad.onnx")
    x, meta = [], []
    for i, (group, split, kind, env, start, mic, play) in enumerate(scenarios()):
        rows, first = extract(vad, mic, play)
        meta.append((group, split, kind, env, start, first, len(x), len(rows)))
        x.extend(rows)
        if i % 250 == 0:
            print(i, len(x), round(time.perf_counter() - t, 1), flush=True)
    fields = ["group", "split", "kind", "env", "start", "first", "offset", "length"]
    args.cache.parent.mkdir(exist_ok=True, parents=True)
    np.savez(args.cache, x=np.stack(x), **dict(zip(fields, zip(*meta))))
    print(args.cache, len(meta), len(x), round(time.perf_counter() - t, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--cache", type=Path, default=CACHE)
    prepare(p.parse_args())
