"""One verified VPT movie at a time. The replay JVM only consumes RGB24."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from integrations.motion.check.ShiroMotionCheck import TIMING
from scripts.minecraft import compile_sources
from scripts.vpt_stream import actions, scan, split, video

MOD = Path("integrations/motion/build/shiro-motion-1.21.1-timing.jar")
JAVA = Path("bench/PulseReplay.java")
SOURCES = [Path("data/vpt_" + s + ".json") for s in ("manifest", "expanded")]
RATES = ("20", "10", "5", "mixed", "4")
TICKS = 160
PATTERN = (1, 2, 1, 4, 1, 3, 1, 1, 2, 2, 3, 1, 2, 1, 4)
DTYPE = np.dtype(
    [
        ("age", "i1"),
        ("repeat", "u1"),
        ("look", ">f4", (2,)),
        ("fresh", "u1"),
        ("camera", ">f4", (2,)),
        ("raw", ">f4", (35,)),
    ]
)
TRAIN = (
    "c06/03261",
    "c06/02369",
    "c07/00237",
    "c07/13663",
    "c08/01608",
    "c08/03025",
    "c09/06984",
    "c09/07530",
    "c10/01311",
    "c10/01745",
    "c06/10442",
    "c07/15989",
    "c08/02374",
    "c09/08106",
    "c10/04760",
    "c07/15718",
    "c07/01738",
    "c07/16904",
    "c06/31371",
    "c08/01723",
    "c10/02953",
)
DEV = ("c06/19002", "c07/11679", "c08/00122", "c10/02662", "c07/14858", "c10/00210")
FLAGS = [
    "-XX:ActiveProcessorCount=1",
    "-XX:-UseSuperWord",
    "-XX:UseAVX=0",
    "-XX:+UseSerialGC",
    "-Xms14m",
    "-Xmx24m",
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def known(part):
    if part not in ("train", "dev"):
        raise ValueError("Training and development only")
    named = {r["episode"]: r for p in SOURCES for r in json.loads(p.read_bytes())}
    rows = [named[k] for k in (TRAIN if part == "train" else DEV)]
    if any(r["fold"] != "train" or r["part"] != part for r in rows):
        raise ValueError("publisher partition")
    if set(DEV) & set(TRAIN) or len(set(DEV + TRAIN)) != len(DEV + TRAIN):
        raise ValueError("duplicate episode")
    return rows


def jvm(classes, task, *args):
    return [
        "java",
        *FLAGS,
        "-cp",
        os.pathsep.join([str(MOD), str(classes)]),
        "dev.shiro.motion." + task,
        *map(str, args),
    ]


def pipe(file, cmd, env=None):
    decode = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-i",
        str(file),
        "-an",
        "-filter_threads",
        "1",
        "-vf",
        "scale=128:72:flags=area,format=rgb24",
        "-fps_mode",
        "passthrough",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(decode, stdout=subprocess.PIPE) as proc:
        try:
            content = subprocess.check_output(cmd, stdin=proc.stdout, env=env)
        finally:
            proc.stdout.close()
    if proc.returncode:
        raise RuntimeError("video decoder")
    return content


def check(z):
    if z.dtype != DTYPE or z.shape != (len(z), 5, TICKS) or not len(z):
        raise ValueError("length")
    if not all(np.isfinite(z[k]).all() for k in z.dtype.names):
        raise ValueError("nonfinite")
    age = z["age"]
    if (
        (age > 3).any()
        or (age < -1).any()
        or ((age[..., 1:] > 0) & (age[..., 1:] != age[..., :-1] + 1)).any()
    ):
        raise ValueError("unexpected age")
    if ((age[..., 1:] >= 0) & (age[..., :-1] < 0)).any() or (age[:, 4, 4:] >= 0).any():
        raise ValueError("reactivation")
    if (
        z["fresh"][age != 0].any()
        or z["camera"][age != 0].any()
        or z["raw"][age != 0].any()
    ):
        raise ValueError("duplicate movement")
    if (
        z["fresh"][..., 0].any()
        or z["camera"][..., 0, :].any()
        or (z["fresh"] > 127).any()
    ):
        raise ValueError("reset or key")


def path(root, episode):
    # Callers supply pre-validated data rows only.
    source = sha(JAVA.read_bytes().replace(b"\r\n", b"\n"))[:12]
    if episode not in TRAIN + DEV:
        raise ValueError("only store known rehearsal records")
    return root / (source + "-" + episode.replace("/", "-") + ".npz")


def load(root, row):
    with np.load(path(root, row["episode"]), allow_pickle=False) as f:
        z = f["z"]
        if (
            str(f["version"]) != TIMING
            or str(f["meta"]) != row["sha256"]
            or str(f["labels"]) != row["actions_sha256"]
            or sha(z.tobytes()) != str(f["trace"])
            or sha(f["truth"].tobytes()) != str(f["sha_y"])
        ):
            raise ValueError("cache binding")
        check(z)
        y = f["truth"]
        if len(z) != row["count"] // TICKS or y.shape != (len(z), TICKS, 11):
            raise ValueError("label length")
        return z, y


def fetch(row, folds, classes, root):
    p = path(root, row["episode"])
    if not p.exists():
        meta, raw = scan(row["group"], row["shard"], folds, row["offset"])
        if any(row.get(k) != v for k, v in meta.items()) or meta["bytes"] > 90_000_000:
            raise ValueError("unexpected recording")
        with TemporaryDirectory(dir=root) as d:
            file = Path(d) / "one.mp4"
            video(row, file)
            result = pipe(file, jvm(classes, "PulseReplay", row["count"]))
        z = np.frombuffer(result, dtype=DTYPE).reshape(row["count"] // TICKS, 5, TICKS)
        check(z)
        y, agreement = actions(raw)
        if agreement != row["axis_agreement"] or len(y) != row["count"]:
            raise ValueError("annotation mismatch")
        y = y[: len(z) * TICKS].reshape(-1, TICKS, 11)
        with p.open("xb") as f:
            np.savez_compressed(
                f,
                z=z,
                truth=y,
                sha_y=sha(y.tobytes()),
                trace=sha(z.tobytes()),
                meta=row["sha256"],
                labels=row["actions_sha256"],
                version=TIMING,
            )
    return load(root, row)


def collect(root):
    if sha(MOD.read_bytes()) != TIMING:
        raise ValueError("wrong controller")
    root.mkdir(exist_ok=True, parents=True)
    folds = split()
    with TemporaryDirectory(dir=root) as d:
        classes = Path(d)
        compile_sources([JAVA], classes, [MOD])
        for r in known("dev") + known("train"):
            print("read", r["episode"], r["bytes"], flush=True)
            z, y = fetch(r, folds, classes, root)
            print("ok", len(z), int(y[..., 0].sum()), int(y[..., 4].sum()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    collect(ap.parse_args().root)
