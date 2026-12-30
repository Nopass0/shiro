"""Pair five Java controllers at the same RGB texture without touching any game."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_impulse_jvm as frozen
from bench import motion_takeoff_dev as dev
from bench.motion_impulse_cache import cache, load
from bench.personal_timing_report import dump
from scripts import motion_impulse as release
from scripts.minecraft import compile_sources

JAVA = (Path("bench/Takeoff.java"), Path("bench/TakeoffReplay.java"))
PARITY = Path("reports/motion-takeoff-parity.json")
M = (*frozen.M, "takeoff")
N = cache.TICKS
OWN = np.dtype(
    [
        ("live", "u1"),
        ("key", "u1"),
        ("camera", ">f4", (2,)),
        ("mask", "u1"),
        ("ns", ">i4"),
    ]
)
RECORD = np.dtype(
    [
        *frozen.RECORD.descr[:-2],
        ("takeoff", "u1"),
        ("guard", "u1", (5,)),
        ("ns", ">i4", (5,)),
    ]
)


def specialize(root):
    # Keep checksummed historic controllers and their exact sources immutable.
    code = (root / "ImpulsePulse.java").read_text(encoding="utf8")
    capture = (root / "ImpulseMotion.java").read_text(encoding="utf8")
    for marker, replacement in (
        (
            "final class ImpulsePulse {",
            "final class ImpulsePulse {\n    private final Takeoff lift = Takeoff.load();",
        ),
        ("veto.record();", "veto.record();\n        lift.advance();"),
        ("delay = 1;", "delay = 1;\n        lift.observe(history, d);"),
        (
            "if (leap) leap = veto.keep(history, p, walk);",
            (
                "boolean pulseJump = leap;\n        if (leap) leap = veto.keep(history, p, walk);\n"
                "        if (!leap && walk && d.forward() && d.jump()) leap = lift.restore(pulseJump);"
            ),
        ),
        ("veto.clear();", "veto.clear();\n        lift.clear();"),
        ("if (!veto.cleared())", "if (!veto.cleared() || !lift.cleared())"),
    ):
        code = release.patch(code, marker, replacement)
    files = []
    for name, source in (("TakeoffPulse", code), ("TakeoffMotion", capture)):
        path = root / (name + ".java")
        path.write_text(
            source.replace("ImpulsePulse", "TakeoffPulse").replace(
                "ImpulseMotion", "TakeoffMotion"
            ),
            encoding="utf8",
        )
        files.append(path)
    return files


def compile_at(root, sdk):
    digest, cp = frozen.compile_at(root, sdk)
    if digest != json.loads(frozen.PARITY.read_bytes())["jar"]:
        raise ValueError("Changed Impulse controller")
    classes = cp[3]
    source = specialize(root)
    compile_sources([*source, *JAVA], classes, cp)
    weights = dev.WEIGHTS.read_bytes()
    if cache.sha(weights) != json.loads(dev.REPORT.read_bytes())["sha256"]:
        raise ValueError("Network differs from development")
    target = classes / "shiro/takeoff.bin"
    target.parent.mkdir(exist_ok=True)
    with target.open("xb") as f:
        f.write(weights)
    return cache.sha(b"".join(p.read_bytes() for p in [*source, *JAVA]) + weights), cp


def decode(raw, length):
    block = N * (frozen.RECORD.itemsize + OWN.itemsize)
    if len(raw) != block * length * len(cache.RATES):
        raise ValueError("Truncated replay")
    z = np.empty((length, len(cache.RATES), N), dtype=RECORD)
    for i in range(length):
        for k in range(len(cache.RATES)):
            start = (i * len(cache.RATES) + k) * block
            first = (i + k) % 2 == 0
            prior = np.frombuffer(
                raw, frozen.RECORD, N, start + (N * OWN.itemsize if first else 0)
            )
            ours = np.frombuffer(
                raw, OWN, N, start + (0 if first else N * frozen.RECORD.itemsize)
            )
            for name in frozen.RECORD.names:
                if name in ("guard", "ns"):
                    z[name][i, k, :, :4] = prior[name]
                else:
                    z[name][i, k] = prior[name]
            if not np.array_equal(ours["camera"], prior["camera"]):
                raise ValueError("Camera changed")
            z["live"][i, k] |= ours["live"] << 4
            z["guard"][i, k, :, 4] = ours["mask"]
            z["ns"][i, k, :, 4] = ours["ns"]
            z["takeoff"][i, k] = ours["key"]
    verify(z)
    return z


def verify(z):
    if z.dtype != RECORD or z.ndim != 3:
        raise ValueError("Bad record")
    prev = np.empty(z.shape, dtype=frozen.RECORD)
    for name in prev.dtype.names:
        prev[name] = z[name][..., :4] if name in ("guard", "ns") else z[name]
    prev["live"] &= 15
    frozen.verify(prev)
    accepted = (z["live"] & 16) != 0
    if (
        not np.array_equal(accepted, (z["live"] & 2) != 0)
        or (z["live"] > 31).any()
        or (z["ns"] < 0).any()
    ):
        raise ValueError("Freeze mismatch")
    count = np.cumsum(z["age"] == 0, axis=-1)
    count[..., 8:] -= count[..., :-8].copy()
    original, old, new = z["fresh"], z["impulse"], z["takeoff"]
    allowed = (
        accepted
        & (z["age"] == 0)
        & (count < 7)
        & ((original & 17) == 17)
        & ((old & 17) == 1)
    )
    allowed[..., :8] = False
    if (((old ^ new) != 0) & (~allowed | ((old ^ new) != 16))).any():
        raise ValueError("Unexpected action")
    guard = dev.fit.frozen.guard(new & 16, True)
    if not np.array_equal(z["guard"][..., 4], (new & 111) | (guard.astype("B") * 16)):
        raise ValueError("Unexpected guard")


def observe(root, cp, row):
    with TemporaryDirectory(dir=root) as working:
        video, out = Path(working) / "one.mp4", Path(working) / "replay.bin"
        row["sha256"] = cache.video(row, video)
        if video.stat().st_size != row["bytes"]:
            raise ValueError("Video size")
        command, env = frozen.pulse.java_command(
            root, cp, "TakeoffReplay", row["count"], out, egl=True
        )
        cache.pipe(video, command, env)
        return decode(out.read_bytes(), row["count"] // N)


def support_probe(root, cp, z, stable):
    # Every request is already final at this point. Repeat only the frozen
    # mechanical guard. Duplicate one arm and substitute Takeoff in the copy.
    previous = frozen.support_probe(root, cp, z, stable)
    extra = z.copy()
    extra["impulse"] = z["takeoff"]
    added = frozen.support_probe(root, cp, extra, stable)
    return np.concatenate([previous, added[..., -1:]], axis=-1)


def parity(work, sdk, source, output):
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work) as temp:
        root = Path(temp)
        digest, cp = compile_at(root, sdk)
        verified = []
        errors = 0
        for row in cache.known("dev"):
            reference, _, stable = load(source, row)
            masks = dev.apply(reference, dev.WEIGHTS.read_bytes())[:4]
            expected = (masks[2][..., 4] != masks[3][..., 4]).sum()
            if not expected:
                continue
            if len(verified):
                break
            z = observe(root, cp, row)
            for field, original in (
                ("base", "repeat"),
                ("look", "look"),
                ("camera", "camera"),
            ):
                if not np.array_equal(z[field], reference[original]):
                    raise ValueError("Different input", field)
            support_probe(root, cp, z, stable)
            for key, action in zip(M[1:], masks, strict=True):
                errors += int(
                    (z[key] != (action @ (1 << np.arange(7))).astype("B")).sum()
                )
            verified.append(
                {
                    "episode": row["episode"],
                    "ticks": int(z.size),
                    "restored": int(expected),
                    "guards": int(z.size * len(M) * 2),
                }
            )
    if not verified or errors:
        raise ValueError("Missing or inconsistent verification", errors)
    dump(
        output,
        {
            "source_digest": digest,
            "weights": cache.sha(dev.WEIGHTS.read_bytes()),
            "errors": errors,
            "verified": verified,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "sdk", "cache", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    parity(args.work, args.sdk, args.cache, args.output)
