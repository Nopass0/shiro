"""Verify the user build's selected examples against the MSVC self-test."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from bench.prism.coast_movie import LABELS, timeline
from scripts.package_windows import PRISM_COAST_SHA, digest

BINARY = "ShiroPrism/ShiroPrism.exe"


def camera(frame):
    if frame.size != (1280, 824):
        raise ValueError("Unexpected canvas dimensions")
    rgb = np.asarray(frame.convert("RGB"))
    # Sample at the centres of the 128 x 72 cells, below all text badges.
    sy, sx = np.mgrid[11:72, :128]
    x = (4.5 * sx + 2).astype(int)
    y = (4.5 * sy + 2).astype(int)
    views = np.stack([rgb[199:523, pos : pos + 576] for pos in (38, 665)])
    return views[:, 46:], views[:, y, x]


def stats(path):
    j = json.loads(path.read_text())
    if j["steps"] != 396 or j["halt_tick"] != 60 or j["restart_on_return"] is not False:
        raise ValueError("Incomplete replay or unsafe restart")
    return j


def check(native, wine, archive, video, meta):
    if digest(archive) != PRISM_COAST_SHA:
        raise ValueError("Unknown ZIP")
    with zipfile.ZipFile(archive) as bundle:
        exe = hashlib.sha256(bundle.read(BINARY)).hexdigest()
    if digest(wine / Path(BINARY).name) != exe:
        raise ValueError("Not the packaged executable")
    runner = json.loads((native / "runner.json").read_text())
    if (
        not runner.get("coast")
        or runner["commit"] != "88fb0cf9aea3c3cb4f90cdf65473d88bf0cb48a1"
    ):
        raise ValueError("Expected the original Windows control from 88fb0cf")
    runner["cpu"] = runner["cpu"].strip()
    movie = json.loads(meta.read_text())
    if (
        digest(video) != movie["video_sha256"]
        or sum(r[2] for r in timeline()) != movie["input_frames"]
        or sum(r[3] for r in timeline()) != movie["output_frames"]
    ):
        raise ValueError("Incomplete video")
    checked = {
        (r["scene"] - 1, r["step"]): r["canvas_rgb_sha256"]
        for r in movie["events"]
        if r["canvas"]
    }
    files = {}
    samples = 0
    for key, label in LABELS.items():
        name = f"prism-{label}.png"
        bmp = wine / f"prism-{label}.bmp"
        proof = bmp if bmp.is_file() else wine / name
        with Image.open(native / name) as win, Image.open(proof) as w:
            a, y = camera(win)
            b, z = camera(w)
            if not np.array_equal(y, z):
                raise ValueError(f"Different camera samples in {name}")
            samples += int(np.prod(y.shape[:-1]))
            if hashlib.sha256(w.convert("RGB").tobytes()).hexdigest() != checked[key]:
                raise ValueError("Movie is not from this build")
            files[name] = {
                "msvc_sha256": digest(native / name),
                "scaled_pixel_mismatches": (a != b).any(-1).sum((1, 2)).tolist(),
            }
    return {
        "workflow_run": 52848366119,
        "artifact": 18281950031,
        "artifact_sha256": "e147a5f7f1dc6692a8e84c109b8bcc91c6ea020430308ec64a58a208722dc374",
        "runner": runner,
        "win32": stats(native / "prism.json"),
        "release": {
            "sha256": digest(archive),
            "exe_sha256": exe,
            "target": "x86_64-pc-windows-gnullvm",
            "wine": stats(wine / "prism.json"),
        },
        "sample_centres": {
            "source_crop": [0, 11, 128, 72],
            "samples": samples,
            "rgb_differences": 0,
        },
        "scaled_crop_per_lane": [576, 278],
        "canvases": files,
        "replay_under_wine": movie,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("native", type=Path)
    cli.add_argument("wine", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("video", type=Path)
    cli.add_argument("meta", type=Path)
    args = cli.parse_args()
    print(json.dumps(check(**vars(args)), indent=2))
