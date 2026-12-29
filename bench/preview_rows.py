"""Causal packet trials, with independent recording days and acoustic paths."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

from bench.duplex import load, onset
from bench.fleurs import recordings
from bench.room import echoes
from bench.turns import DAY, ENV
from scripts.sound_data import ROOT as SOUNDS
from shira.acoustic import COMMANDS
from shira.duplex import Front
from shira.prefix import PACKET, Mel

FRAMES = 76
N = FRAMES * PACKET
TARGET = Path("data/cache/preview")
NAMES = ("train", "dev", "test")
BASE = Path(".local/models")
MODEL = Path("models")


def streams(part):
    far, near = [], []
    seen = set()

    def keep(x):
        key = hashlib.sha256(x.tobytes()).digest()
        if key in seen:
            return False
        seen.add(key)
        return True

    for i, (_, _, samples) in enumerate(recordings()):
        split = 2 if i % 8 == 0 else 1 if i % 8 == 1 else 0
        if split != part or not keep(samples):
            continue
        if len(far) < 10:
            far.append(samples)
        else:
            near.append(("sentence", 0, samples[:23600]))
    if len(far) < 10:
        raise ValueError("FLEURS data is missing")
    root = Path("data/raw/speech/ru")
    for f in sorted(root.glob("*/*.wav")):
        day = f.name[:10]
        split = 2 if day in ("2023-06-23", "2023-06-26") else 1 if day in DAY else 0
        if split != part:
            continue
        pcm = load(f)
        if keep(pcm):
            k = COMMANDS.index(f.parent.name) if f.parent.name in COMMANDS else 0
            near.append(("command" if k else "word", k, pcm))
    for f in sorted(SOUNDS.glob("*.wav")):
        if max(0, int(f.name[0]) - 3) != part:
            continue
        pcm = load(f)
        off = np.random.default_rng(3822 + len(near)).integers(0, len(pcm) - 22800)
        if keep(pcm):
            near.append(("ambient", 0, pcm[off : off + 22800]))
    if not any(r[0] == "ambient" for r in near) or not any(r[1] for r in near):
        raise ValueError("download Speech Commands and ESC-10")
    ref = np.concatenate(far)
    for i, (kind, k, x) in enumerate(near):
        count = 4 if k else 2 if part or kind != "sentence" else 1
        for j in range(count):
            seed = 183121 + 1000003 * part + 7 * i + j
            rng = np.random.default_rng(seed)
            env = ENV[j] if k else ("dry" if not j else ENV[rng.integers(1, 4)])
            pre = int(rng.integers(4200, min(12160, N - len(x) - 6912)))
            offset = int(rng.integers(len(ref) - N))
            play = ref[offset : offset + N] if env != "dry" else np.zeros(N, "<i2")
            mic = echoes(play, env, seed, "test" if part == 2 else "dev")
            level = 19000.0 if j == 0 else rng.uniform(3000, 22000)
            mic[pre : pre + len(x)] += x.astype("f") * (
                level / max(300.0, np.max(np.abs(x.astype("f"))))
            )
            first = pre + onset(x)
            last = pre + len(x) - onset(x[::-1])
            yield (
                i,
                k,
                kind,
                ENV.index(env),
                first,
                last,
                np.clip(mic, -32768, 32767).astype("<i2"),
                play,
            )
    for i in range(160 if part == 0 else 90):
        seed = 18137711 + i + part * 234
        offset = np.random.default_rng(seed).integers(len(ref) - N)
        play = ref[offset : offset + N]
        env = 1 + i % 3
        mic = echoes(play, ENV[env], seed, "test" if part == 2 else "dev")
        yield (
            len(near) + i,
            0,
            "far",
            env,
            -1,
            -1,
            np.clip(mic, -32768, 32767).astype("<i2"),
            play,
        )


class SilentSpot:
    """Training only. Avoid invoking the older network until comparing it."""

    def reset(self):
        pass

    def push(self, pcm):
        return 0, 0.0


def cache(part, base, models, folder, baseline):
    t = time.perf_counter()
    events = []

    def receive(e):
        if e["event"] in ("keyword", "stop"):
            events.append((frame, e["code"]))

    pipe = Front(base, models, receive, lambda *_: None, lambda *_: None)
    if hasattr(pipe, "preview"):
        pipe.preview = None
    if not baseline:
        pipe.spot = SilentSpot()
    meta = []
    features = []
    masks = []
    reset = []
    for i, (source, key, kind, env, first, last, mic, ref) in enumerate(streams(part)):
        pipe.reset()
        events.clear()
        data = np.zeros_like(mic)
        voice = np.zeros(FRAMES, bool)
        end = np.zeros(FRAMES, bool)
        for frame, (a, b) in enumerate(
            zip(mic.reshape(-1, PACKET), ref.reshape(-1, PACKET), strict=True)
        ):
            active = pipe.active
            pipe.packet(a, b, playing=bool(env))
            end[frame] = active and not pipe.active
            if active and pipe.duration <= 32 and pipe.active:
                voice[frame] = True
            if pipe.ring["mic"]:
                data[frame * PACKET : (frame + 1) * PACKET] = pipe.ring["mic"][-1]
        cuts = list(np.where(end)[0] + 1)
        pieces = np.split(data, np.array(cuts, dtype=int) * PACKET)
        features.append(
            np.concatenate([Mel().frames(z) for z in pieces if len(z)]).astype("e")
        )
        event = events[0] if events else (-1, 0)
        meta.append((source, key, kind, env, first, last, *event))
        masks.append(voice)
        reset.append(end)
        if i % 250 == 0:
            print(NAMES[part], i, round(time.perf_counter() - t, 2), flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    fields = ["source", "key", "kind", "env", "first", "last", "at", "old"]
    path = folder / (NAMES[part] + ".npz")
    np.savez(
        path,
        x=np.stack(features),
        mask=np.stack(masks),
        end=np.stack(reset),
        **dict(zip(fields, zip(*meta), strict=True)),
    )
    print(path, len(meta), round(time.perf_counter() - t, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=NAMES)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--models", type=Path, default=MODEL)
    p.add_argument("--folder", type=Path, default=TARGET)
    args = p.parse_args()
    s = NAMES.index(args.split)
    cache(s, args.base, args.models, args.folder, s != 0)
