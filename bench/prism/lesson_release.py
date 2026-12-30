"""Match the optional lesson to the Windows runner, reviewed binary and replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from bench.prism.coast_movie import LABELS as BASE
from bench.prism.coast_release import BINARY, camera, stats
from bench.prism.lesson_movie import LABELS, timeline
from scripts.package_windows import PRISM_LESSON_SHA, digest

ARTIFACT = "6ff42ea7f76915ea0014c4b433a1e29de227aa008e5d91043e3628c27ff49cbd"
COMMIT = "5fccb13043f3868469200a4f271a3769f50e42a2"


def checked(report):
    j = json.loads(report.read_text())
    if j.get("ticks") != 640 or not all(
        j.get(k) is True
        for k in (
            "render_included",
            "cancelled",
            "cleared_on_map",
            "frozen_input_discarded",
        )
    ):
        raise ValueError("Incomplete abort checks")
    steps = j["steps"]
    if len(steps) != 4 or [s["finish"] for s in steps] != [0, 0, 148, 148]:
        raise ValueError("Unexpected end states")
    if steps[2] != steps[3] or steps[3] != {
        "attempts": 2,
        "finish": 148,
        "hits": 0,
        "removed_side": 0,
        "delayed_jump": 2,
        "joint": 9,
    }:
        raise ValueError("Unconfirmed retry")
    return j


def attest(artifact, native):
    if digest(artifact) != ARTIFACT:
        raise ValueError("Unknown control artifact")
    names = {"runner.json", "prism.json", "lesson.json"} | {
        f"prism-{label}.png" for label in [*BASE.values(), *LABELS.values(), "cancel"]
    }
    with zipfile.ZipFile(artifact) as z:
        if len(z.namelist()) != len(names) or set(z.namelist()) != names:
            raise ValueError("Unexpected control files")
        for name in names:
            if z.read(name) != (native / name).read_bytes():
                raise ValueError(f"Control mismatch at {name}")
    host = json.loads((native / "runner.json").read_text())
    if host["commit"] != COMMIT or not (host["lesson"] and host["coast"]):
        raise ValueError("Incorrect runner")
    return host


def verify_extract(archive, wine):
    if digest(archive) != PRISM_LESSON_SHA:
        raise ValueError("Unknown ZIP")
    with zipfile.ZipFile(archive) as bundle:
        for path in bundle.namelist():
            target = wine / Path(path).relative_to("ShiroPrism")
            if target.read_bytes() != bundle.read(path):
                raise ValueError(f"Unexpected extracted file {target}")
    return digest(wine / Path(BINARY).name)


def check(artifact, native, wine, archive, video, meta):
    host = attest(artifact, native)
    exe = verify_extract(archive, wine)
    win, local = checked(native / "lesson.json"), checked(wine / "lesson.json")
    if win["steps"] != local["steps"]:
        raise ValueError("Different trajectory outcomes")
    movie = json.loads(meta.read_text())
    if (
        digest(video) != movie["video_sha256"]
        or sum(r[2] for r in timeline()) != movie["input_frames"]
        or sum(r[3] for r in timeline()) != movie["output_frames"]
    ):
        raise ValueError("Incomplete video")
    clips = {
        LABELS[r["scene"] - 1, r["step"]]: r["canvas_rgb_sha256"]
        for r in movie["events"]
        if r["canvas"]
    }
    if set(clips) != set(LABELS.values()):
        raise ValueError("Missing lesson evidence")
    files = {}
    samples = 0
    for label in [*BASE.values(), *LABELS.values(), "cancel"]:
        name = f"prism-{label}.png"
        bmp = wine / f"prism-{label}.bmp"
        proof = bmp if bmp.is_file() else wine / name
        with Image.open(native / name) as f, Image.open(proof) as g:
            a, y = camera(f)
            b, z = camera(g)
            if not np.array_equal(y, z):
                raise ValueError(f"Different camera samples in {name}")
            samples += int(np.prod(y.shape[:-1]))
            rgb = hashlib.sha256(g.convert("RGB").tobytes()).hexdigest()
            if label in clips and clips[label] != rgb:
                raise ValueError(f"Unexpected replay canvas {name}")
            files[name] = {
                "msvc_sha256": digest(native / name),
                "wine_rgb_sha256": rgb,
                "scaled_pixel_mismatches": (a != b).any(-1).sum((1, 2)).tolist(),
            }
    return {
        "workflow_run": 52856268799,
        "job": 163626219193,
        "artifact": 18283818286,
        "artifact_sha256": ARTIFACT,
        "runner": host,
        "win32": {"paced": stats(native / "prism.json"), "lesson": win},
        "release": {
            "sha256": digest(archive),
            "exe_sha256": exe,
            "target": "x86_64-pc-windows-gnullvm",
            "wine": {"paced": stats(wine / "prism.json"), "lesson": local},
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
    for arg in ("artifact", "native", "wine", "archive", "video", "meta"):
        cli.add_argument(arg, type=Path)
    print(json.dumps(check(**vars(cli.parse_args())), indent=2))
