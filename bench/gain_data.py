"""Streaming pixel motion and action extraction. No clip or video frame survives."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.vpt_stream import actions, scan, split, video

ROOT = Path(__file__).resolve().parents[1]
SETS = {
    "train": ("c06/19240", "c07/00000"),
    "dev": ("c07/00478",),
    "test": ("c08/00801", "c09/02859", "c10/00000"),
}
MANIFESTS = ("data/vpt_manifest.json", "data/vpt_expanded.json")
PERIODS = (1, 2, 4)
POINTS = (
    np.stack(np.meshgrid(np.arange(10, 120, 15), np.arange(8, 60, 12)), axis=-1)
    .astype(np.float32)
    .reshape(-1, 2)
)


def select():
    rows = {}
    for name in MANIFESTS:
        for r in json.loads((ROOT / name).read_bytes()):
            if r["episode"] in rows:
                raise ValueError("duplicate episode")
            rows[r["episode"]] = r
    result = {}
    for subset, ids in SETS.items():
        active = []
        for key in ids:
            row = rows[key]
            if row["part"] != subset or row["fold"] != (
                "test" if subset == "test" else "train"
            ):
                raise ValueError("episode belongs to another split")
            if not 5000 <= row["count"] <= 6200 or row["bytes"] > 145_000_000:
                raise ValueError("wrong recording size")
            active.append(row)
        result[subset] = active
    train = {r["group"] for s in ("train", "dev") for r in result[s]}
    if any(r["group"] in train for r in result["test"]):
        raise ValueError("shared group")
    return result


def measure(first, fresh):
    q, valid, err = cv2.calcOpticalFlowPyrLK(
        first,
        fresh,
        POINTS,
        None,
        winSize=(11, 11),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.03),
    )
    # OpenCV does not define err for failed correspondences.
    bad = (valid[:, 0] == 0) | (~np.isfinite(q).all(1)) | (~np.isfinite(err[:, 0]))
    out = np.concatenate((POINTS - q, valid, err), axis=1)
    out[bad] = 0.0
    return out


def frames(path, width, height, crop=False):
    if crop and (width, height) != (384, 216):
        raise ValueError("crop")
    filt = (
        "crop=416:234:112:62," if crop else ""
    ) + f"scale={width}:{height}:flags=area,format=rgb24"
    return [
        "ffmpeg",
        "-nostdin",
        "-nostats",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-i",
        str(path),
        "-an",
        "-filter_threads",
        "1",
        "-vf",
        filt,
        "-fps_mode",
        "passthrough",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-",
    ]


def extract(path, count):
    # Same visual sampling contract as Motion. Only the upper 60 green
    # scanlines enter flow. No letters, faces, game objects or audio.
    histories = {}
    vectors = {p: [] for p in PERIODS}
    clock = {p: [] for p in PERIODS}
    with subprocess.Popen(frames(path, 128, 72), stdout=subprocess.PIPE) as proc:
        assert proc.stdout
        with proc.stdout:
            for i in range(count):
                raw = proc.stdout.read(128 * 72 * 3)
                if len(raw) != 128 * 72 * 3:
                    raise ValueError("short clip")
                fresh = np.frombuffer(raw, "u1").reshape(72, 128, 3)[:60, :, 1].copy()
                for p in PERIODS:
                    if i % p:
                        continue
                    if p in histories:
                        begin = time.perf_counter_ns()
                        value = measure(histories[p], fresh)
                        clock[p].append(time.perf_counter_ns() - begin)
                        vectors[p].append(value)
                    histories[p] = fresh
            if proc.stdout.read(1):
                raise ValueError("trailing frames")
        if proc.wait(timeout=60):
            raise RuntimeError("ffmpeg decode failed")
    return {p: (np.stack(vectors[p]), np.array(clock[p])) for p in PERIODS}


def fetch(row, work, folds):
    desc, labels = scan(row["group"], row["shard"], folds, row["offset"])
    if any(desc[k] != row[k] for k in desc):
        raise ValueError("episode manifest mismatch")
    y, check = actions(labels)
    if check != row["axis_agreement"] or len(y) != row["count"]:
        raise ValueError("action audit")
    movie = work / "sample.mp4"
    video(row, movie)
    return movie, y[:, -1].copy()


def cached_dev(path):
    """The exact, already verified local sample can be reused offline."""
    row = select()["dev"][0]
    with (path / "sample.mp4").open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != row["sha256"]:
            raise ValueError("dev clip")
    with np.load(path / "testYUV.npz", allow_pickle=False) as z:
        data = z["actions"].astype("<f4")
    if (
        hashlib.sha256(data.tobytes()).hexdigest()
        != "1e012b72d9375e24f4264af3622ccc3e88d5abfe578e0b8fbfca7e8e40f45be1"
    ):
        raise ValueError("dev commands")
    return path / "sample.mp4", data[:, -1].copy()


def prepare(work, dev=None):
    cv2.setNumThreads(1)
    work.mkdir(parents=True, exist_ok=True)
    folds = split()
    for subset in ("train", "dev"):
        for row in select()[subset]:
            name = row["episode"].replace("/", "_")
            dst = work / (name + ".npz")
            if dst.exists():
                raise FileExistsError(dst)
            with tempfile.TemporaryDirectory(dir=work) as folder:
                if subset == "dev" and dev:
                    path, yaw = cached_dev(dev)
                else:
                    path, yaw = fetch(row, Path(folder), folds)
                fields = extract(path, row["count"])
            np.savez(
                dst,
                yaw=yaw,
                episode=row["episode"],
                **{f"lk{p}": fields[p][0] for p in PERIODS},
            )
            print(name, len(yaw), flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("--dev", type=Path)
    args = ap.parse_args()
    prepare(args.work, args.dev)
