"""Run an offline Brush filter after the unmodified, published Packed JAR."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_brush as brush
from bench import motion_drift_jvm as replay
from bench import motion_packed as cpu
from bench import motion_pulse_cache as cache
from bench.motion_impulse_cache import space
from bench.motion_impulse_fit import guard
from bench.personal_timing_report import dump
from scripts import minecraft, motion_packed
from scripts.motion_packed_zip import KNOWN

JAVA = (Path("bench/Brush.java"), Path("bench/BrushReplay.java"), cache.JAVA)
DEV = "c10/00210"
BOUND = 142 * 1024**2
DTYPE = np.dtype(
    [
        ("age", "i1"),
        ("fresh", "u1"),
        ("camera", ">f4", (2,)),
        ("before", ">f4", (2,)),
        ("after", ">f4", (2,)),
        ("guard", "u1"),
        ("ns", ">i4"),
        ("raw", ">f4", (35,)),
    ]
)


def compile_at(work, jar):
    if cache.sha(jar.read_bytes()) != KNOWN:
        raise ValueError("Expected the released Motion v3.1 JAR")
    resources = work / "shiro"
    resources.mkdir()
    payload = brush.WEIGHTS.read_bytes()
    brush.decode(payload)
    (resources / "brush.bin").write_bytes(payload)
    # Make a second copy with read-only access to otherwise private, causal
    # history. The original implementation is loaded from the measured JAR.
    source = motion_packed.sources(work)[1].read_text("utf8")
    target = work / "BrushDrift.java"
    text = re.sub(r"\bDrift\b", "BrushDrift", source)
    start = "    void clear() {"
    if text.count(start) != 1:
        raise ValueError("Drift layout")
    target.write_text(
        text.replace(
            start,
            """    Controller.Decision filter(Brush gate,Controller.Decision candidate) {
        return gate.apply(history,(float)Integer.bitCount(recent)/span,candidate);
    }

"""
            + start,
        ),
        encoding="utf8",
        newline="\n",
    )
    minecraft.compile_sources([*JAVA, target], work, [jar])
    # Neither kernel nor trial should silently come from the test folder.
    if any(
        (work / motion_packed.PREFIX / (n + ".class")).exists()
        for n in ("Controller", "Drift", "Trial", "Packed")
    ):
        raise RuntimeError("Shadow class")
    return [jar, work]


def check(z):
    if (
        z.dtype != DTYPE
        or z.shape != (len(z), 5, cache.TICKS)
        or not len(z)
        or not all(np.isfinite(z[f]).all() for f in z.dtype.names)
    ):
        raise ValueError("Invalid observation trace")
    age = z["age"]
    if (
        (age < -1).any()
        or (age > 3).any()
        or (age[:, :, 0] != 0).any()
        or ((age[..., 1:] > 0) & (age[..., 1:] != age[..., :-1] + 1)).any()
        or ((age[..., 1:] >= 0) & (age[..., :-1] < 0)).any()
        or (age[:, 4, 4:] >= 0).any()
        or (z["ns"] < 0).any()
        or (z["fresh"] > 127).any()
    ):
        raise ValueError("Invalid timing")
    for name in ("camera", "before", "after", "fresh", "guard"):
        if z[name][age != 0].any() or z[name][:, :, 0].any():
            raise ValueError("Stale or unarmed output")
    keys = z["fresh"]
    recorded = (keys & 111) | (guard(keys & 16, True).astype("u1") << 4)
    if not np.array_equal(recorded, z["guard"]):
        raise ValueError("Trial key state mismatch")
    before = z["before"].astype("f")
    after = z["after"].astype("f")
    brush.drift.validate(z["camera"], before)
    drop = (before != after).any(-1)
    if after[drop].any() or not np.array_equal(
        brush.drift.sign(before), brush.drift.sign(after)
    ):
        raise ValueError("New motion, partial deletion, or changed direction")
    brush.validate(z, before, drop)
    return drop


def predict(z):
    drop = check(z)
    before = z["before"].astype("f")
    frozen = brush.drift.decode(brush.drift.WEIGHTS.read_bytes())
    reference = brush.drift.correct(z, frozen)
    max_degrees = float(abs(reference - before).max())
    if max_degrees > 0.0002 or not np.array_equal(
        brush.drift.sign(reference), brush.drift.sign(before)
    ):
        raise ValueError("Wrong base model")
    masks = brush.decisions(z, before, brush.decode(brush.WEIGHTS.read_bytes()))
    if not np.array_equal(drop, masks["brush"]):
        raise ValueError("Different Java and Python decisions")
    return masks, max_degrees


def observe(work, cp, row, labels):
    count = row["count"]
    if not 340 <= count <= 20000 or space(work) + row["bytes"] + 32000 > BOUND:
        raise ValueError("Movie or temporary storage limit")
    with TemporaryDirectory(dir=work) as tmp:
        movie = Path(tmp) / "one.mp4"
        row["sha256"] = cache.video(row, movie)
        if movie.stat().st_size != row["bytes"]:
            raise ValueError("Incomplete movie")

        def run(block, *args):
            command = cpu.command(cp, "scalar", "BrushReplay", count, *args)
            data = cache.pipe(movie, command)
            z = np.frombuffer(data, dtype=DTYPE).reshape(count // block, 5, cache.TICKS)
            check(z)
            return z

        # This child only gets RGB, never annotations.
        cold = run(cache.TICKS)
        path = Path(tmp) / "demonstration.keys"
        path.write_bytes(replay.support(labels, count))
        adapted = run(replay.PAIR, path)
    return cold, adapted


def parity(work, jar, root):
    row = next(x for x in cache.known("dev") if x["episode"] == DEV)
    meta, payload = cache.scan(row["group"], row["shard"], cache.split(), row["offset"])
    if any(row[k] != v for k, v in meta.items()) or row["bytes"] > 65_000_000:
        raise ValueError("Unexpected development source")
    with TemporaryDirectory(dir=work) as tmp:
        folder = Path(tmp)
        cp = compile_at(folder, jar)
        cold, learned = observe(folder, cp, meta, payload)
        if meta["sha256"] != row["sha256"]:
            raise ValueError("Development movie hash")
    old = cache.load(root, row)[0]
    if any(
        cold[field].tobytes() != old[field].tobytes()
        for field in ("age", "fresh", "camera", "raw")
    ):
        raise ValueError("Rehearsal replay disagreement")
    checks = {}
    for key, z in (("cold", cold), ("lesson", learned)):
        masks, worst = predict(z)
        checks[key] = {
            "windows": len(z),
            "ticks": z.size,
            "max_drift_error_deg": worst,
            "gate_disagreements": 0,
            "suppressed": masks["brush"].sum(axis=(0, 2)).tolist(),
            "filter_us": cpu.latency(z["ns"][z["age"] == 0].astype(int).tolist()),
        }
    return {
        "episode": DEV,
        "weights": cache.sha(brush.WEIGHTS.read_bytes()),
        "jar": KNOWN,
        "rates": cache.RATES,
        "decisions": checks,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "jar", "cache", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    dump(args.output, parity(args.work, args.jar, args.cache))
