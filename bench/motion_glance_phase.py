"""Recover the unfiltered per-tick phase diagnostic on the four earlier clips."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from bench import motion_glance as scene
from bench import motion_glance_stream as stream
from bench.motion_anchor_report import BOUND, combine, used
from bench.motion_anchor_studio import java
from bench.personal_timing_report import dump
from scripts import minecraft
from scripts import vpt_stream as vpt
from scripts.motion_fresh import sha


def read(folder, cp, row, folds):
    metadata, raw = vpt.scan(row["group"], row["shard"], folds, row["offset"])
    if any(row[k] != v for k, v in metadata.items()):
        raise ValueError("Archive identity")
    data = []
    movie = folder / "test.mp4"
    try:
        vpt.video(row, movie)
        cmd = java(cp, "AnchorStream")
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
            try:
                for tick, image in enumerate(stream.video.frames(row, movie)):
                    p.stdin.write(stream.video.small(image).tobytes())
                    p.stdin.flush()
                    if tick > 0:
                        data.extend([stream.record(p), stream.record(p)])
                    else:
                        stream.record(p)
                    if tick % 20 < 17:
                        stream.record(p)
            finally:
                p.stdin.close()
                if p.wait() != 0:
                    raise RuntimeError("Replay")
    finally:
        if movie.exists():
            movie.unlink()
    y, _ = vpt.actions(raw)
    z = stream.load(data).reshape(-1, 2)
    q = z[:, 1].copy()
    q["state"] *= z[:, 0]["state"]
    return stream.phase(y, q)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jar", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("report", type=Path)
    args = ap.parse_args()
    if (
        sha(args.jar.read_bytes())
        != json.loads(scene.earlier.FREEZE.read_bytes())["fabric_sha256"]
    ):
        raise ValueError("Expected the first read-only JAR")
    args.work.mkdir(parents=True, exist_ok=True)
    folds = vpt.split()
    output = []
    with TemporaryDirectory(dir=args.work) as tmp:
        folder = Path(tmp)
        minecraft.compile_sources([scene.SRC / "AnchorStream.java"], folder, [args.jar])
        cp = os.pathsep.join(map(str, (args.jar, folder)))
        for row in json.loads(scene.DEV.read_bytes())["recordings"]:
            if used(args.work) + row["bytes"] + 2**20 > BOUND:
                raise RuntimeError("Storage limit")
            output.append(read(folder, cp, row, folds))
    dump(args.report, combine(output))


if __name__ == "__main__":
    main()
