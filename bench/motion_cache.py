"""Streaming feature preparation. The native kernel sees only current and past pixels."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from scripts.vpt_stream import HEIGHT, ROOT, WIDTH, cache_path

FEATURES = 244
PIXELS = WIDTH * HEIGHT * 3 // 2
KERNEL = Path(__file__).with_name("motion_features.cpp")


def kernel(path=Path("runs/mc")):
    path.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(KERNEL.read_bytes()).hexdigest()[:14]
    lib = path / ("motion-" + sha + (".dll" if sys.platform == "win32" else ".so"))
    if not lib.exists():
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(KERNEL),
                "-o",
                str(lib),
            ],
            check=True,
        )
    fn = ctypes.CDLL(str(lib.resolve())).shiro_motion
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int

    def use(frames):
        if not (
            frames.ndim == 2
            and frames.shape[1] == PIXELS
            and frames.dtype == np.uint8
            and frames.flags.c_contiguous
        ):
            raise ValueError("luma/chroma dimensions")
        x = np.empty((len(frames), FEATURES), "f")
        if fn(frames.ctypes.data, len(frames), x.ctypes.data) != FEATURES:
            raise ValueError("native features")
        return x

    return use, sha


def build(root, out):
    use, sha = kernel()
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted(root.glob("c??-?????.npz")):
        dest = out / path.name
        if dest.exists():
            with np.load(dest, allow_pickle=False) as z:
                if z["kernel"].item() == sha:
                    continue
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(z["meta"].tobytes())
            if path != cache_path(root, meta["episode"]):
                raise ValueError("file identity")
            x = use(z["frames"])
            y = z["actions"]
            if len(y) != len(x) or not np.isfinite(x).all():
                raise ValueError("label alignment")
            tmp = dest.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(f, x=x.astype("e"), y=y, meta=z["meta"], kernel=sha)
            tmp.replace(dest)
        count += 1
        if count % 16 == 0:
            print(count, path.stem, flush=True)
    print(count, "new clips", sha)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("data/cache/motion"))
    args = p.parse_args()
    build(args.source, args.out)
