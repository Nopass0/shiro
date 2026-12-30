"""Collect grid optical flow and the independent centre reader on the same video pairs."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from bench import motion_glance as glance
from bench.motion_anchor_report import BOUND, used
from bench.motion_glance_stream import video
from scripts import vpt_stream as vpt
from scripts.motion_fresh import sha

# First records from each of the selected training archives. No earlier test
# recordings are relabelled for learning or used for development.
TRAIN = (
    ("c07", 210),
    ("c10", 3),
    ("c08", 26),
    ("c09", 135),
    ("c07", 222),
    ("c10", 20),
    ("c09", 130),
    ("c08", 42),
    ("c07", 204),
    ("c10", 16),
    ("c08", 2),
    ("c09", 143),
    ("c06", 50),
    ("c07", 240),
    ("c10", 12),
    ("c09", 150),
)
DEV = (("c07", 111), ("c08", 41), ("c09", 142), ("c10", 22))
CLASS = "PeripheralPair"
ROOT = Path(__file__).resolve().parent
CODE = ROOT / (CLASS + ".java")
OPT = {
    "winSize": (11, 11),
    "maxLevel": 1,
    "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.01),
    "minEigThreshold": 0.0001,
}
X, Y = np.meshgrid([15, 31, 47, 64, 81, 97, 113], [12, 24, 36, 48, 60])
GRID = np.stack((X, Y), axis=-1).astype("f").reshape(-1, 1, 2)
CX = 64
CY = 36
KNOWN = (X - 64) ** 2 + (Y - 36) ** 2 > 12**2
HEIGHT = 72
WIDTH = 128
META = (35, 5)


def alignment(a, b):
    q, good, err = cv2.calcOpticalFlowPyrLK(a, b, GRID, None, **OPT)
    # Invalid forward matches may leave arbitrary coordinates. They are never
    # passed to the reverse search or the learner.
    good = (good[:, 0] > 0) & np.isfinite(q[:, 0]).all(1)
    good &= (
        (q[:, 0, 0] >= 6)
        & (q[:, 0, 0] < WIDTH - 6)
        & (q[:, 0, 1] >= 6)
        & (q[:, 0, 1] < HEIGHT - 6)
    )
    q[~good] = GRID[~good]
    back, valid, dev = cv2.calcOpticalFlowPyrLK(b, a, q, None, **OPT)
    good &= (valid[:, 0] > 0) & np.isfinite(back[:, 0]).all(1)
    result = np.zeros(META, np.float32)
    result[good, :2] = q[good, 0] - GRID[good, 0]
    result[good, 2] = np.hypot(*(back[good, 0] - GRID[good, 0]).T)
    result[good, 3] = np.maximum(dev[good, 0], err[good, 0])
    result[good, 4] = 1
    if not np.isfinite(result).all():
        raise RuntimeError("Invalid flow")
    return result


def sequence(movie, row, cp):
    result = []
    center = []
    command = glance.studio.java(cp, CLASS)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        prev = None
        try:
            for frame in video.frames(row, movie):
                rgb = video.small(frame)
                p.stdin.write(rgb.tobytes())
                p.stdin.flush()
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                if prev is not None:
                    pl = alignment(prev, gray)
                    result.append(pl)
                    center.append(glance.stream.record(p))
                prev = gray
        finally:
            p.stdin.close()
            if p.wait():
                raise RuntimeError("RGB baseline")
    return np.array(result), glance.stream.load(center)


def manifest(folds, key):
    group, shard = key[:2]
    row, raw = vpt.scan(group, shard, folds, key[2] if len(key) > 2 else 0)
    expected = "train" if key in TRAIN + DEV else "test"
    if row["fold"] != expected or row["bytes"] > 133_000_000:
        raise ValueError("Source", row)
    y, audit = vpt.actions(raw)
    row["mouse_pose"] = audit
    return row, y


def compile_at(target, jar):
    cp = glance.compile_at(target, jar)
    glance.minecraft.compile_sources([CODE], target, [jar, target])
    return cp


def store(key, folder):
    return folder / ("-".join(map(str, key)) + ".npz")


def collect(keys, folder, root, jar):
    if (
        root.resolve() != folder.resolve()
        and root.resolve() not in folder.resolve().parents
    ):
        raise ValueError("Scratch directory")
    folder.mkdir(parents=True, exist_ok=True)
    folds = vpt.split()
    digest = signature()
    with TemporaryDirectory(dir=folder) as tmp:
        cp = compile_at(Path(tmp), jar)
        for key in keys:
            cache = store(key, folder)
            if cache.is_file():
                with np.load(cache) as x:
                    if str(x["source"]) != digest:
                        raise ValueError("Old cache")
                continue
            row, y = manifest(folds, key)
            print("Processing", row["episode"], row["count"], row["bytes"], flush=True)
            if row["bytes"] + used(root) + 2**20 > BOUND:
                raise ValueError("Scratch limit")
            movie = Path(tmp) / "single.mp4"
            row["sha256"] = vpt.video(row, movie)
            features, center = sequence(movie, row, cp)
            movie.unlink()
            if len(features) + 1 != len(y) or len(center) != len(features):
                raise RuntimeError("Frame count")
            tmpcache = Path(tmp) / "feat.npz"
            np.savez_compressed(
                tmpcache,
                y=y,
                features=features.astype("f2"),
                center=center,
                source=digest,
                meta=json.dumps(row),
            )
            tmpcache.replace(cache)
            print("Ready", cache.stem, used(root) // 2**20, "MiB", flush=True)


def signature():
    return sha(
        b"".join(
            q.read_bytes()
            for q in (
                CODE,
                Path(__file__),
                Path(video.__file__),
                glance.SRC / "GlanceReplay.java",
            )
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--jar", type=Path, required=True)
    p.add_argument("--storage", type=Path)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    gather = (
        TRAIN[:4] + DEV[:2] if a.pilot else TRAIN[:4] + DEV[:2] + TRAIN[4:] + DEV[2:]
    )
    collect(gather, a.work, a.storage or a.work, a.jar)


if __name__ == "__main__":
    main()
