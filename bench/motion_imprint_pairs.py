"""Assemble paired 8s demonstrations and 8s continuations using the archived v3.1 policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_pulse_cache as replay
from scripts import minecraft
from scripts import vpt_stream as vpt

T = 160
GAP = 20
N = 2 * T + GAP
RATES = ("20", "10", "5", "mixed", "4")
BUDGET = 490 * 1024**2
OLD = "15d4f58c45cb3de743bc952369fe4c528a144a4b396f840cbd70f7631f1a2e81"
JAVA = Path(__file__).with_name("ImprintPairs.java")
SOURCE = Path("reports/motion-periphery-readout.json")
PACKED = np.dtype(
    [
        ("age", "i1"),
        ("keys", "u1"),
        ("guard", "u1"),
        ("angle", ">f4", (2,)),
        ("raw", ">f4", (20,)),
    ]
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source():
    return hashlib.sha256((sha(Path(__file__)) + sha(JAVA) + OLD).encode()).hexdigest()


def known():
    lookup = {
        q["episode"]: q["part"]
        for f in replay.SOURCES
        for q in json.loads(f.read_bytes())
    }
    catalog = json.loads(SOURCE.read_bytes())
    rows = catalog["train"] + catalog["dev"]
    # Use the original partition of the archived v3.1 model. No frames
    # from a tuning recording may become a train example in this study.
    if len({r["episode"] for r in rows}) != 20 or any(
        r["fold"] != "train" for r in rows
    ):
        raise ValueError("Distinct training worlds")
    output = {
        part: [r for r in rows if lookup[r["episode"]] == part]
        for part in ("train", "dev")
    }
    if [len(s) for s in output.values()] != [16, 4]:
        raise ValueError("Development allocation changed")
    return output


def support(y):
    if y.ndim != 2 or y.shape[1] != 11 or not np.isin(y[:, :7], (0, 1)).all():
        raise ValueError("Key labels")
    split = y[: len(y) // N * N].reshape(-1, N, 11)
    taught = split[:, :T, :7]
    if not len(taught):
        raise ValueError("Incomplete pair")
    keys = np.sum(taught * (1 << np.arange(7)), axis=-1)
    return keys.astype("u1").tobytes(), split[:, -T:].copy()


def compile_at(folder, jar):
    if sha(jar) != OLD:
        raise ValueError("Use the archived v3.1 build")
    minecraft.compile_sources([JAVA], folder, [jar])
    return os.pathsep.join((str(jar), str(folder)))


def validate(z):
    if z.dtype != PACKED or z.ndim != 3 or z.shape[1:] != (11, T):
        raise ValueError("Wrong telemetry")
    for key in ("angle", "raw"):
        if not np.isfinite(z[key]).all():
            raise ValueError("Nonfinite")
    age = z["age"]
    if (
        (age < -1).any()
        or (age > 3).any()
        or (age[:, 0] != 0).any()
        or (age[:, 9:, 4:] != -1).any()
    ):
        raise ValueError("Invalid age sequence")
    if not np.array_equal(age[:, 1::2], age[:, 2::2]):
        raise ValueError("Frame mismatch")
    for field in ("keys", "angle", "guard"):
        q = z[field]
        if q[age != 0].any() or q[:, :, 0].any():
            raise ValueError("Stale commands")
    if ((z["keys"] ^ z["guard"]) & 111).any() or (z["keys"] > 127).any():
        raise ValueError("Invalid guard")
    if (np.abs(z["angle"]) > np.array([9, 14])).any():
        raise ValueError("Angles")


def replay_pair(movie, cp, y, folder):
    teaching, query = support(y)
    labels = folder / "support.bin"
    labels.write_bytes(teaching)
    cmd = [
        *minecraft.java_cmd(),
        "-XX:ActiveProcessorCount=1",
        "-XX:+UseSerialGC",
        "-Xmx60m",
        "-cp",
        cp,
        "dev.shiro.motion.ImprintPairs",
        str(len(y)),
        str(labels),
    ]
    packed = replay.pipe(movie, cmd)
    z = np.frombuffer(packed, PACKED).reshape(-1, 11, T)
    validate(z)
    if len(z) != len(query):
        raise ValueError("Wrong pair count")
    return z, np.frombuffer(teaching, np.uint8).reshape(-1, T), query


def used(folder):
    return sum(
        p.stat().st_size
        for p in folder.rglob("*")
        if p.is_file() and not p.is_symlink()
    )


def obtain(row, folds, folder, storage, cp):
    expected, raw = vpt.scan(row["group"], row["shard"], folds, row["offset"])
    if any(row.get(k) != item for k, item in expected.items()):
        raise ValueError("Unexpected catalog row")
    y, audit = vpt.actions(raw)
    if row["count"] != len(y) or not np.isfinite(y).all():
        raise ValueError("Number of frames")
    if used(storage) + row["bytes"] + 7 * 1024**2 > BUDGET:
        raise ValueError("Cache budget")
    with TemporaryDirectory(dir=folder) as tmp:
        movie = Path(tmp) / "single.mp4"
        digest = vpt.video(row, movie)
        z, key, q = replay_pair(movie, cp, y, Path(tmp))
    return z, key, q, {**expected, "sha256": digest, "mouse_pose": audit}


def path(folder, row):
    return folder / (row["episode"].replace("/", "-") + ".npz")


def read(folder, row):
    with np.load(path(folder, row), allow_pickle=False) as z:
        if str(z["signature"]) != source() or json.loads(str(z["meta"])) != row:
            raise ValueError("Cache mismatch")
        array = z["data"]
        validate(array)
        return array, z["demo"], z["query"]


def collect(folder, storage, jar):
    folder.mkdir(exist_ok=True, parents=True)
    if not folder.resolve().is_relative_to(storage.resolve()):
        raise ValueError("Storage")
    folds = vpt.split()
    with TemporaryDirectory(dir=folder) as tmp:
        cp = compile_at(Path(tmp), jar)
        for role, part in known().items():
            for row in part:
                dest = path(folder, row)
                if dest.exists():
                    read(folder, row)
                    continue
                print(role, row["episode"], row["bytes"], flush=True)
                data, demo, query, meta = obtain(row, folds, folder, storage, cp)
                if row != meta:
                    raise ValueError("Annotation audit")
                temporary = Path(tmp) / "next.npz"
                np.savez_compressed(
                    temporary,
                    signature=source(),
                    data=data,
                    demo=demo,
                    query=query,
                    meta=json.dumps(meta),
                )
                temporary.replace(dest)
                print(len(demo), "pairs", used(storage) // 2**20, "MiB", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--storage", type=Path)
    p.add_argument("--jar", type=Path, required=True)
    a = p.parse_args()
    collect(a.work, a.storage or a.work, a.jar)


if __name__ == "__main__":
    main()
