"""Fault injection and normal scene controls. The JVM sees only RGB images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_still_fit as fit
from bench.motion_pulse_cache import JAVA, MOD, TICKS, TIMING, jvm, pipe, sha
from scripts.minecraft import compile_sources
from scripts.vpt_stream import video

SOURCES = [
    *fit.CLASSES,
    Path("integrations/motion/still/Still.java"),
    JAVA,
    Path("bench/StillProbe.java"),
]
ARM = np.dtype(
    [
        ("age", "i1"),
        ("mask", "u1"),
        ("look", ">f4", (2,)),
        ("feature", ">i4"),
        ("ns", ">i4"),
    ]
)
TRACE = np.dtype([("age", "u1"), ("reverse", "u1"), ("arm", ARM, (2,))])
MODES = (
    "clean",
    "dot",
    "bar",
    "subtitles",
    "noise",
    "quantization",
    "chat_noise",
    "ranking",
    "two_bars",
    "pulse",
    "offsets",
)
RATES = ("20", "10", "5", "mixed")
SEED = 94205
START = 87
END = 101
MAXIMUM = 15


def panel(held=False):
    rows = [(r, 0, 0) for r in range(len(RATES))]
    for k in range(1, len(MODES) if held else 7):
        rows.extend([(0, k, 0), (1, k, 0), (2, k, 0)])
    rows.extend((0, k, 1) for k in range(len(MODES) if held else 7))
    return rows


def string(plan):
    return ",".join("-".join(map(str, r)) for r in plan)


def build(classes, weights):
    if sha(MOD.read_bytes()) != TIMING:
        raise ValueError("controller mismatch")
    compile_sources(SOURCES, classes, [MOD])
    (classes / "shiro").mkdir()
    (classes / "shiro" / "still.bin").write_bytes(weights.read_bytes())


def key(work, row, weights, plan, maximum):
    signature = sha(
        b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in SOURCES)
        + weights.read_bytes()
        + str((SEED, plan, maximum)).encode()
    )
    return work / (signature[:12] + "-" + row["episode"].replace("/", "-") + ".npz")


def verify(z):
    if z.dtype != TRACE or z.ndim != 3 or z.shape[-1] != TICKS or z.size == 0:
        raise ValueError("shape")
    actual = z["age"].astype(int)
    if (
        (z["reverse"] > 1).any()
        or actual[..., 0].any()
        or ((actual[..., 1:] != 0) & (actual[..., 1:] != 1 + actual[..., :-1])).any()
    ):
        raise ValueError("source")
    for mode in range(2):
        a = z["arm"][..., mode]
        age = a["age"]
        if (age[..., 0] != 0).any() or (age > 3).any() or (age < -1).any():
            raise ValueError("age")
        if ((age[..., 1:] >= 0) & (age[..., :-1] < 0)).any() or (
            (age[..., 1:] > 0) & (age[..., 1:] != age[..., :-1] + 1)
        ).any():
            raise ValueError("reset")
        if ((age[..., 1:] < 0) & (age[..., :-1] >= 0) & (age[..., :-1] != 3)).any():
            raise ValueError("early stop")
        if (
            a["mask"][age != 0].any()
            or a["look"][age != 0].any()
            or (a["mask"] > 127).any()
        ):
            raise ValueError("stale output")
        mask = a["mask"]
        if (
            mask[..., 0].any()
            or a["look"][..., 0, :].any()
            or ((mask & 3) == 3).any()
            or ((mask & 12) == 12).any()
            or (mask[((mask & 1) == 0) | ((mask & 64) != 0)] & 32).any()
        ):
            raise ValueError("controls")
        if (
            (a["ns"] < a["feature"]).any()
            or (a["feature"] < 0).any()
            or not np.isfinite(a["look"]).all()
        ):
            raise ValueError("numeric")


def replay(classes, meta, plan, weights, work, cap):
    n = meta["count"] // TICKS
    maximum = min(cap, n)
    path = key(work, meta, weights, plan, maximum)
    if not path.exists():
        with TemporaryDirectory(dir=work) as folder:
            movie = Path(folder) / "one.mp4"
            meta["sha256"] = video(meta, movie)
            cmd = jvm(
                classes,
                "StillProbe",
                meta["count"],
                maximum,
                SEED + int(meta["sha256"][:6], 16),
                string(plan),
            )
            out = pipe(movie, cmd)
        z = np.frombuffer(out, TRACE).reshape(maximum, len(plan), TICKS).copy()
        if (z["reverse"] > 1).any():
            raise ValueError("order")
        reverse = z["reverse"] != 0
        z["arm"][reverse] = z["arm"][reverse][:, ::-1]
        verify(z)
        with path.open("xb") as f:
            np.savez_compressed(f, z=z, meta=json.dumps(meta), trace=sha(z.tobytes()))
    with np.load(path, allow_pickle=False) as f:
        z = f["z"]
        row = json.loads(str(f["meta"]))
        if sha(z.tobytes()) != str(f["trace"]) or any(
            row[k] != v for k, v in meta.items()
        ):
            raise ValueError("cache identity")
        if z.shape != (maximum, len(plan), TICKS) or z.dtype != TRACE:
            raise ValueError("length")
        verify(z)
    return z, row


def evaluate(z, plan):
    report = {}
    for j, (rate, mode, freeze) in enumerate(plan):
        key = f"{RATES[rate]}_{MODES[mode]}" + ("_stop" if freeze else "")
        info = {"windows": len(z)}
        actual = z["age"][:, j]
        if freeze and (actual[:, START:END] <= 0).any():
            raise ValueError("scene did not stop")
        for arm, name in enumerate(("exact", "learned")):
            observation = z["arm"][:, j, :, arm]
            age = observation["age"]
            mask = observation["mask"]
            angles = observation["look"]
            moving = (mask != 0) | (np.abs(angles) >= 0.75).any(-1)
            nonzero = (mask != 0) | (angles != 0).any(-1)
            eligible = age[:, START - 1] >= 0
            stop = age[:, START + 3] < 0
            accept = age == 0
            span = slice(1, START) if freeze else slice(1, None)
            stale = actual[:, span] != 0
            new = ~stale
            early = accept[:, span]
            triggered = moving[:, span]
            m = {
                "live": int(new.sum()),
                "live_dropped": int((new & ~early).sum()),
                "held": int(stale.sum()),
                "held_accepted": int((stale & early).sum()),
                "held_motion": int((stale & triggered).sum()),
                "held_any_nonzero": int((stale & nonzero[:, span]).sum()),
                "cancelled": int((age[:, span][:, -1] < 0).sum()),
            }
            if freeze:
                m.update(
                    started=int(eligible.sum()),
                    cancel4=int((eligible & stop).sum()),
                    cancelled_end=int((eligible & (age[:, END - 1] < 0)).sum()),
                    motion_while_frozen=int(moving[eligible, START:END].sum()),
                    nonzero_while_frozen=int(nonzero[eligible, START:END].sum()),
                    accepted_while_frozen=int(accept[eligible, START:END].sum()),
                    has_motion_while_frozen=int(
                        moving[eligible, START:END].any(1).sum()
                    ),
                )
            info[name] = m
        report[key] = info
    return report


def dev(work, weights, cap, folder):
    work.mkdir(exist_ok=True, parents=True)
    panels = panel()
    data = []
    with TemporaryDirectory(dir=work) as d:
        root = Path(d)
        build(root, weights)
        for meta in fit.rows("dev"):
            print("Replay", meta["episode"], flush=True)
            z, _ = replay(root, meta, panels, weights, work, cap)
            data.append(z)
    result = evaluate(np.concatenate(data, dtype=TRACE), panels)
    with folder.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cap", type=int, default=6)
    a = p.parse_args()
    dev(a.work, a.weights, a.cap, a.out)
