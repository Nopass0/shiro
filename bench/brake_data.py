"""Time labels for an early stop detector. Keep synthetic voices in their own split."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from bench.duplex import onset
from bench.preview_rows import FRAMES, NAMES, PACKET, N
from shira.prefix import Mel


def piper(folder, part):
    path = folder / NAMES[part]
    for row in json.loads((path / "index.json").read_text(encoding="utf8")):
        samples = np.load(path / row["name"], allow_pickle=False)
        if (
            samples.dtype != np.dtype("<i2")
            or samples.ndim != 1
            or sha256(samples.tobytes()).hexdigest() != row["sha256"]
        ):
            raise ValueError("Changed test input")
        yield (1 if row["label"] else 0), row["voice"], samples


def synthetic(folder, part):
    r = np.random.default_rng(30235 + part)
    rows = []
    for k, voice, x in piper(folder, part):
        for env in range(2 if part == 0 else 1):
            pcm = x.astype("f")
            if env == 1:
                pcm = resample_poly(pcm, int(r.integers(87, 115)), 100)
            samples = np.zeros(N, "f")
            pre = int(r.integers(4000, 8000))
            pcm = pcm[: N - pre - 2200]
            n = len(pcm)
            first = pre + onset(pcm)
            last = pre + n - onset(pcm[::-1])
            if env:
                echoes = np.zeros_like(pcm)
                for _ in range(4):
                    offset = int(r.integers(140, 1150))
                    if offset < n:
                        echoes[offset:] += r.uniform(-0.25, 0.32) * pcm[:-offset]
                pcm = pcm + echoes
            samples[pre : pre + n] = pcm * r.uniform(0.14, 1.0)
            samples += r.normal(0, r.uniform(0.4, 130 if env else 3), N)
            x0 = np.clip(samples, -32768, 32767).astype("<i2")
            y = Mel().frames(x0)
            mask = (np.arange(1, FRAMES + 1) * PACKET >= first + 1152) & (
                np.arange(1, FRAMES + 1) * PACKET <= last + 4500
            )
            rows.append((k, voice, first, last, y, mask))
    k, voice, first, last, x, mask = (np.asarray(c) for c in zip(*rows, strict=True))
    return {
        "key": k,
        "kind": voice,
        "first": first,
        "last": last,
        "x": x.astype("e"),
        "mask": mask,
        "end": np.zeros_like(mask),
    }


def combine(dest, root, folder, part):
    name = NAMES[part] + ".npz"
    extra = synthetic(folder, part)
    with np.load(root / name, allow_pickle=False) as z:
        arrays = {k: np.concatenate([z[k], v]) for k, v in extra.items()}
    dest.mkdir(exist_ok=True, parents=True)
    np.savez(dest / name, **arrays)
    print(
        name,
        len(arrays["key"]),
        np.bincount(arrays["key"], minlength=13)[:3],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--real", type=Path, default=Path("data/cache/preview"))
    p.add_argument("--synthetic", type=Path, default=Path("runs/quiet/synthetic"))
    p.add_argument("--parts", choices=NAMES, nargs="+", default=["train", "dev"])
    a = p.parse_args()
    for part in a.parts:
        combine(a.out, a.real, a.synthetic, NAMES.index(part))


if __name__ == "__main__":
    main()
