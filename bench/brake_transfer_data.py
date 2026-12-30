"""Disjoint speaker and exact-signal hygiene for short-word transfer."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from bench.brake_memory import samples
from bench.duplex import onset
from bench.preview_rows import NAMES
from shira.prefix import PACKET, Mel, features


def pack(waves, labels, rng, category):
    # Align to a random packet phase. The classifier does not see this label.
    n = 56 * PACKET
    rows = []
    seen = set()
    for x, label in zip(waves, labels, strict=True):
        key = sha256(x.tobytes()).digest()
        if key in seen:
            continue
        seen.add(key)
        if np.abs(x.astype("i4")).max() < 100:
            continue
        first = onset(x)
        last = len(x) - onset(x[::-1])
        if last <= first:
            continue
        a = rng.integers(5200, 8400)
        src = max(0, first - a)
        dest = max(0, a - first)
        b = min(n - dest, len(x) - src)
        spec = np.zeros(n, "f")
        spec[dest : dest + b] = x[src : src + b].astype("f") * rng.uniform(0.43, 1.0)
        if label and (last - first > n - a - 2400 or last - first < 1460):
            continue
        spec += rng.normal(0, rng.uniform(0.12, 9.0), n)
        seq = features(Mel().frames(np.clip(spec, -32768, 32767).astype("<i2")))
        rows.append((seq, a, a + last - first, int(bool(label)), category))
    return rows


def build(a):
    rng = np.random.default_rng(568901)
    # The raw Russian training set contains four acoustics per word.
    with np.load(a.root / "train.npz", allow_pickle=False) as z:
        clips = features(z["x"].astype("f"))
        first = z["first"]
        last = z["last"]
        good = z["key"] == 1
    start = np.clip((first - 6656) // PACKET, 0, 20)
    selected = clips[np.arange(len(clips))[:, None], start[:, None] + np.arange(56)]
    russian = list(
        zip(
            selected,
            first - start * PACKET,
            last - start * PACKET,
            good,
            np.zeros(len(good), "u1"),
            strict=True,
        )
    )
    earlier = set()
    splits = {}
    for part in NAMES:
        items = list(samples(a.tts / part))
        excluded = [i for i, (r, _) in enumerate(items) if r["sha256"] in earlier]
        splits[part] = excluded
        earlier.update(r["sha256"] for r, x in items)
        if part == "train":
            x = [x for _, x in items]
            y = [r["label"] for r, _ in items]
            russian.extend(pack(x, y, rng, 1))
    print("russian", len(russian), splits, flush=True)
    if a.english:
        with np.load(a.english, allow_pickle=False) as z:
            en = z["split"] == 0
            labels = z["label"][en]
            wave = z["wave"][en]
        russian.extend(pack(wave, labels == "stop", rng, 2))
    arrays = {
        k: np.asarray(v, dtype=d)
        for k, d, v in zip(
            ("x", "first", "last", "target", "source"),
            ("f", "i4", "i4", "u1", "u1"),
            zip(*russian, strict=True),
            strict=True,
        )
    }
    arrays["dev_skip"] = np.asarray(splits["dev"], dtype="i4")
    arrays["test_skip"] = np.asarray(splits["test"], dtype="i4")
    np.savez(a.out, **arrays)
    counts = np.bincount(arrays["source"] * 2 + arrays["target"], minlength=6).reshape(
        -1, 2
    )
    print(
        json.dumps(
            {"counts": counts.tolist(), "sha": sha256(a.out.read_bytes()).hexdigest()}
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("tts", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--english", type=Path)
    build(p.parse_args())
