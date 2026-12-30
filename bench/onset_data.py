"""Turn-level splits from bench.turns with the Rust microphone feature frontend."""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import time
import hashlib

import numpy as np

from .turns import CACHE, scenarios

WIDTH = 26
DEPTH = 5
ROOT = Path("runs/onset")


def extractor(path):
    lib = ctypes.CDLL(str(path.resolve()))
    f = lib.extract
    pcm = np.ctypeslib.ndpointer(dtype=np.int16, ndim=1, flags="C_CONTIGUOUS,ALIGNED")
    rows = np.ctypeslib.ndpointer(
        dtype=np.float32, ndim=2, flags="C_CONTIGUOUS,ALIGNED,WRITEABLE"
    )
    f.argtypes = [ctypes.c_size_t, pcm, pcm, rows]
    f.restype = None

    def features(mic, ref):
        if mic.shape != ref.shape or len(mic) % 512:
            raise ValueError("expected synchronized frames")
        n = len(mic) // 512
        out = np.empty((n, WIDTH), "f")
        f(
            n,
            np.require(mic, dtype="<i2", requirements=["C", "A"]),
            np.require(ref, dtype="<i2", requirements=["C", "A"]),
            out,
        )
        if not np.isfinite(out).all():
            raise ValueError("invalid microphone features")
        return out

    return features


def build(args):
    f = extractor(args.lib)
    cache = {
        k: v for k, v in np.load(args.turns, allow_pickle=False).items() if k != "x"
    }
    lengths = cache["length"]
    x = np.empty((int(lengths.sum()), WIDTH), "f")
    speeds = []
    t = time.perf_counter()
    digest = hashlib.sha256()
    n = 0
    for i, (group, split, kind, env, start, mic, ref) in enumerate(scenarios()):
        assert all(
            v == cache[k][i]
            for v, k in zip(
                (group, split, kind, env, start),
                ("group", "split", "kind", "env", "start"),
            )
        )
        a = cache["offset"][i]
        b = a + lengths[i]
        assert a == n and b - a > 0
        z = (b - a) * 512
        d = time.perf_counter()
        x[a:b] = f(mic[:z], ref[:z])
        speeds.append((time.perf_counter() - d) / (b - a) * 1e6)
        digest.update(mic[:z].tobytes())
        digest.update(ref[:z].tobytes())
        n = b
        if i % 900 == 0:
            print(
                i,
                n,
                round(float(np.median(speeds)), 2),
                "us",
                round(time.perf_counter() - t, 2),
                flush=True,
            )
    assert n == len(x)
    print(n, np.percentile(speeds, [50, 95, 99]), digest.hexdigest(), flush=True)
    np.savez(args.out, x=x, **cache, speeds=np.array(speeds), digest=digest.hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lib", type=Path, default=ROOT / "libfeatures.so")
    p.add_argument("--turns", type=Path, default=CACHE)
    p.add_argument("--out", type=Path, default=ROOT / "input.npz")
    build(p.parse_args())
