"""Offline check of the packaged Java 21 controller on real development RGB.

Use the decoded unmodified top-down 128x72 RGB24 from bench.motion_java.
The Java program reads labels in the 8s demonstration only. Independent Python
reference reconstructs both cold video streams and the seven-logit update.
"""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from bench.motion_cache import kernel
from bench.motion_coach import CONFIG, MODEL, SCORE, SHOW, UNIT, evaluate, read
from bench.motion_eval import load, output
from bench.motion_java import CONTROLLER, PACKAGE, digest
from shira.motion import decode

FILE = Path(__file__).with_name("CoachCheck.java")


def yuv(rgb):
    # Match Controller.convert at the input of the fixed motion kernel.
    x = rgb.astype(np.int32).reshape(-1, 36, 2, 64, 2, 3)
    flat = x.sum((2, 4))
    r, g, b = (flat[..., i] for i in range(3))
    lum = ((66 * r + 129 * g + 25 * b + 512) >> 10) + 16
    sub = flat.reshape(-1, 18, 2, 32, 2, 3).sum((2, 4))
    r, g, b = (sub[..., i] for i in range(3))
    u = ((-38 * r - 74 * g + 112 * b + 2048) >> 12) + 128
    v = ((112 * r - 94 * g - 18 * b + 2048) >> 12) + 128
    return (
        np.concatenate([a.reshape(len(x), -1) for a in (lum, u, v)], axis=1)
        .clip(0, 255)
        .astype("B")
    )


def check(path, features, jar, dest):
    import torch

    torch.set_num_threads(1)
    binary = Path("models/motion/quiet.bin")
    with np.load(features, allow_pickle=False) as z:
        meta = json.loads(z["meta"].tobytes())
        target = z["actions"]
    if meta["part"] != "dev" or len(target) != meta["count"]:
        raise ValueError("expected development labels")
    if not any(
        meta == row
        for row in read(Path("data/vpt_manifest.json"))
        + read(Path("data/vpt_expanded.json"))
    ):
        raise ValueError("wrong manifest")
    rgb = np.memmap(path, dtype="B", mode="r").reshape(len(target), 72, 128, 3)
    teacher = read(Path("reports/motion_coach_dev.json"))["chosen"]["parameters"]
    starts = list(range(0, len(target) - UNIT + 1, UNIT))
    n = len(starts)
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        tape = tmp / "input"
        with tape.open("xb") as f:
            f.write(n.to_bytes(4, "big"))
            for i in starts:
                for j in range(i, i + SHOW):
                    f.write(rgb[j].tobytes())
                    f.write(bytes([int(target[j, :7] @ (1 << np.arange(7)))]))
                f.write(rgb[i + UNIT - SCORE : i + UNIT].tobytes())
        subprocess.run(
            [
                "java",
                "-m",
                "jdk.compiler/com.sun.tools.javac.Main",
                "-cp",
                str(jar),
                "-d",
                str(tmp),
                str(FILE),
            ],
            check=True,
        )
        flags = [
            "-XX:ActiveProcessorCount=1",
            "-XX:-UseSuperWord",
            "-XX:UseAVX=0",
            "-XX:+UseSerialGC",
            "-Xms14m",
            "-Xmx24m",
        ]
        subprocess.run(
            [
                "java",
                *flags,
                "-cp",
                os.pathsep.join([str(jar), str(tmp)]),
                PACKAGE + ".CoachCheck",
                str(tape),
                str(tmp / "out"),
            ],
            check=True,
        )
        f = (tmp / "out").read_bytes()
    dtype = np.dtype(
        [
            ("bias", ">f4", (7,)),
            ("decisions", [("key", ">i4"), ("angle", ">f4", (2,))], (SCORE,)),
        ]
    )
    values = np.frombuffer(f, dtype, count=n)
    costs = np.frombuffer(f, ">i8", offset=values.nbytes).reshape(3, 4).tolist()
    model = load(MODEL)
    use, sha = kernel()
    z = np.empty((n, 2, SHOW, 50), "f")
    y = np.zeros((n, 2, SHOW, 11), "f")
    for k, first in enumerate(starts):
        for part, at in enumerate((first, first + UNIT - SCORE)):
            x = use(yuv(rgb[at : at + SHOW]))
            z[k, part] = output(model, x)
            if part == 0:
                y[k, part] = target[at : at + SHOW]
    data = (*decode(z)[:2], y, np.arange(n), read(CONFIG)["decision"])
    k, a, _, offset = evaluate(data, teacher, return_arrays=True)
    bits = k[:, :, :7] @ (1 << np.arange(7))
    err = float(abs(values["bias"] - offset[:, 0]).max())
    wrong = int(np.sum(bits != values["decisions"]["key"]))
    delta = float(abs(a - values["decisions"]["angle"]).max())
    result = {
        "episode": meta["episode"],
        "rgb": digest(path),
        "jar": digest(jar),
        "weights": digest(binary),
        "kernel": sha,
        "source": digest(CONTROLLER),
        "windows": n,
        "flags": flags,
        "taught": n * SHOW,
        "predicted": n * SCORE,
        "masks_different": wrong,
        "bias_max_abs": err,
        "angles_max_deg": delta,
        "timed_each": (n - 2) * SHOW,
        "ns_p50_p95_p99_max": dict(
            zip(("with_update", "application", "update_only"), costs, strict=True)
        ),
    }
    print(json.dumps(result, indent=2), flush=True)
    if err > 1e-4 or wrong or delta > 0.001:
        raise ValueError("JVM differs from reference")
    dest.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rgb", type=Path)
    ap.add_argument("npz", type=Path)
    ap.add_argument("jar", type=Path)
    ap.add_argument("report", type=Path)
    a = ap.parse_args()
    check(a.rgb, a.npz, a.jar, a.report)
