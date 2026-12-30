"""Construct same-event and distractor searches. Never train on a test file or room."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from bench.known_rooms import NAMES, load
from shira.known_sound import EVERY, HOP, LEARN, PACKET, SPAN, compare, enroll, spectrum

CLIPS = Path("data/manifests/known_audio.json")
MANIFEST = "39b62fcb5d8b8c24437aeb5fe5be829763543be79d02d5cf6e89b1fa6a0546b5"
ROOT = Path("runs/listening")
PARTS = ("train", "val", "test")
SHIFT = HOP * EVERY
REF = LEARN * PACKET
T = 28 * SHIFT
ZEN = ("mild", "room", "hard")
KINDS = (*ZEN, "similar", "different", "noise")
SNR = (23, 12, 4)
ANCHOR = (SPAN + 1) * HOP


def clips(home, split):
    raw = CLIPS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("source manifest")
    items = json.loads(raw)["clips"]
    for part, c, num, sha, size, key in items:
        if part != split:
            continue
        with np.load(home / "pcm" / f"{num}.npz", allow_pickle=False) as z:
            v = z["data"]
            if (
                v.dtype != np.dtype("<i2")
                or v.shape != (size,)
                or hashlib.sha256(v.tobytes()).hexdigest() != key
                or (int(z["id"]), int(z["code"]), str(z["sha"])) != (num, c, sha)
            ):
                raise ValueError("unexpected PCM")
            yield c, num, v.astype("f") / 32768


def draw(x, n, rng):
    i = rng.integers(len(x) - n + 1)
    return x[i : i + n]


def crop(x, rng):
    # Sample a position with probability proportional to energy, then
    # vary its position inside the recording. No leading/trailing time tags.
    y = np.pad(x, (0, (-len(x)) % PACKET))
    p = (y.reshape(-1, PACKET) ** 2).mean(1, dtype="d")
    block = int(rng.choice(len(p), p=(p + 1e-14) / (p + 1e-14).sum()))
    start = block * PACKET - rng.integers(5500, REF - 5500)
    if len(x) >= REF:
        start = int(np.clip(start, 0, len(x) - REF))
    else:
        start = int(np.clip(start, len(x) - REF, 0))
    dst = np.zeros(REF, "f")
    left = max(0, -start)
    source = x[max(0, start) : start + REF]
    dst[left : left + len(source)] = source
    return dst


def power(x):
    return float(np.sqrt(np.mean(x * x, dtype="d")))


def pcm(x, rng):
    return np.rint(
        x * (rng.uniform(0.09, 0.91) * 32767 / max(float(np.max(abs(x))), 1e-6))
    ).astype("<i2")


def distract(x, room, snr, rng):
    noise = draw(room, len(x), rng)
    return x + noise * (10 ** (-snr / 20) * power(x) / max(power(noise), 1e-6))


def build_query(x, room, level, rng):
    # Short-path amplitude reflections, mild tilt in spectral response
    # and independent gain. Playback rate and phase are unobserved at inference.
    speed = float(1 + rng.uniform(-1, 1) * (0.004, 0.018, 0.032)[level])
    v = np.interp(np.arange(0, len(x) - 1, speed), np.arange(len(x)), x).astype("f")
    start = int(rng.integers(1400, T - len(v) - 1400))
    out = np.zeros(T, "f")
    out[start : start + len(v)] = v
    if level:
        for dt in (
            rng.integers(25, 115),
            rng.integers(130, 530),
            rng.integers(630, 1300),
        ):
            out[start + dt : start + dt + len(v)] += (
                v * rng.uniform(-0.24, 0.31) * level / 2
            )
        out[1:] += rng.uniform(-0.37, 0.62) * out[:-1]
    return pcm(distract(out, room, SNR[level], rng), rng), start, speed


def rows(ref, query):
    # First call of Stream.step at t=768 ms compares the first 41 zeros/frames
    # through t=656..768 ms, as if the preceding audio had been silence.
    y = spectrum(np.pad(query.astype("f") / 32768, (HOP, 0)))
    assert len(y) == T // HOP
    x = compare(ref, np.pad(y, ((EVERY - 1, 0), (0, 0))))
    return x


def trials(home, split, repeats):
    index = PARTS.index(split)
    pool = list(clips(home, split))
    rel = [load(home, name) for name in NAMES[index]]
    print(split, len(pool), Counter(x[0] for x in pool), flush=True)
    for c, num, src in pool:
        same = [i for t, _, i in pool if t == c and i is not src]
        others = [i for t, _, i in pool if t != c]
        if not same:
            raise ValueError("need two independent recordings")
        for rep in range(repeats):
            rng = np.random.default_rng((984311, index, num, rep))

            def room(rng=rng):
                return rel[int(rng.integers(len(rel)))]

            x = crop(src, rng)
            base = pcm(distract(x, room(), rng.uniform(23, 42), rng), rng)
            ref = enroll(base, with_position=True)
            if ref is None:
                raise ValueError(f"unusable reference {num}")
            template, pos = ref
            for kind in range(len(KINDS)):
                if kind == 5:
                    target = pcm(draw(room(), T, rng), rng)
                    expected = end = start = -1
                else:
                    data = x
                    level = kind
                    if kind >= 3:
                        choose = same if kind == 3 else others
                        data = crop(choose[int(rng.integers(len(choose)))], rng)
                        level = int(rng.integers(3))
                    target, start, speed = build_query(data, room(), level, rng)
                    end = (pos + ANCHOR) / speed + start if kind < 3 else -1
                    expected = (
                        round(end / SHIFT - SPAN // EVERY + 0.375) if kind < 3 else -1
                    )
                yield (
                    c,
                    num,
                    rep,
                    kind,
                    expected,
                    round(end),
                    base,
                    template,
                    target,
                    start if kind < 3 else -1,
                )


def prepare(home, split, out, repeats):
    meta = []
    features = []
    for c, num, rep, kind, step, end, _, sig, target, _ in trials(home, split, repeats):
        meta.append((c, num, rep, kind, step, end))
        features.append(rows(sig, target))
        if len(meta) % 450 == 0:
            print(len(meta), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    m = np.array(meta, dtype="<i4")
    x = np.stack(features)
    if not np.isfinite(x).all():
        raise ValueError("unstable features")
    np.savez(out / f"{split}.npz", meta=m, x=x)
    print(
        x.shape,
        x.dtype,
        hashlib.sha256(m.tobytes() + x.tobytes()).hexdigest(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", nargs="+", choices=PARTS)
    p.add_argument("--home", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT)
    a = p.parse_args()
    for split in a.split:
        prepare(a.home, split, a.out, 4 if split == "train" else 2)
