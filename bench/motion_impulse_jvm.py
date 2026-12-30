"""Paired GL replay and independent physical guard checks for a jump veto."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_impulse_dev as dev
from bench import motion_pulse_eval as pulse
from bench.motion_impulse_cache import cache, load
from bench.personal_timing_report import dump
from scripts import motion_impulse as release

M = (*pulse.MASKS, "impulse")
JAVA = Path("bench/ImpulseCheck.java")
PROBES = [*pulse.PROBES, JAVA]
PARITY = Path("reports/motion-impulse-parity.json")
RECORD = np.dtype(
    [
        ("age", "u1"),
        ("live", "u1"),
        ("base", "u1"),
        ("look", ">f4", (2,)),
        ("fresh", "u1"),
        ("camera", ">f4", (2,)),
        ("pulse", "u1"),
        ("impulse", "u1"),
        ("guard", "u1", (4,)),
        ("ns", ">i4", (4,)),
    ]
)


def compile_at(root, sdk):
    jar, cp = release.compile_at(root, sdk, egl=True, scenarios=PROBES)
    return cache.sha(jar.read_bytes()), cp


def verify(z):
    if (
        z.dtype != RECORD
        or not len(z)
        or z.shape != (len(z), len(pulse.RATES), pulse.TICKS)
    ):
        raise ValueError("Invalid Impulse trace")
    old = np.zeros_like(z, dtype=pulse.RECORD)
    for name in pulse.RECORD.names:
        if name in ("guard", "ns"):
            old[name] = z[name][..., :3]
        elif name == "live":
            old[name] = z[name] & 7
        else:
            old[name] = z[name]
    pulse.verify(old)
    if (
        (z["ns"] < 0).any()
        or (z["live"] > 15).any()
        or not np.isin(z["live"] & 14, [0, 14]).all()
    ):
        raise ValueError("Cancellation or latency mismatch")
    age = z["age"]
    before, after = z["pulse"], z["impulse"]
    veto = before ^ after
    if (
        ((after & ~before) != 0).any()
        or (veto & ~np.uint8(16)).any()
        or veto[..., :8].any()
    ):
        raise ValueError("A veto must only remove an existing jump request")
    widths = np.minimum(np.arange(1, pulse.TICKS + 1), 8)
    count = np.cumsum(age == 0, axis=-1)
    count[..., 8:] -= count[..., :-8].copy()
    if veto[(age != 0) | (8 * count >= 7 * widths)].any():
        raise ValueError("Veto outside sparse observations")
    for i, name in enumerate(M):
        key = z[name]
        expected = dev.fit.guard(key & 16, True)
        if not np.array_equal(z["guard"][..., i], (key & 111) | (16 * expected)):
            raise ValueError("Reference guard mismatch", name)
    if (z["live"][:, 4, 4:] & 14).any():
        raise ValueError("4 Hz must stop")


def observe(root, cp, row):
    with TemporaryDirectory(dir=root) as working:
        movie, out = Path(working) / "one.mp4", Path(working) / "ticks.bin"
        row["sha256"] = cache.video(row, movie)
        if movie.stat().st_size != row["bytes"]:
            raise ValueError("Wrong video size")
        cmd, env = pulse.java_command(
            root, cp, "ImpulseCheck", row["count"], out, egl=True
        )
        cache.pipe(movie, cmd, env)
        z = np.fromfile(out, RECORD).reshape(
            row["count"] // pulse.TICKS, len(pulse.RATES), pulse.TICKS
        )
    verify(z)
    return z


def support_probe(root, cp, z, stable):
    """Feed support only to a fresh process that calls the guard on saved requests."""
    if stable.shape != (len(z), pulse.TICKS):
        raise ValueError("Bad support length")
    mask = np.stack([z[k] for k in M], -2)
    leap = ((mask & 16) != 0).astype("B")
    supplied = stable[:, None, None, :]
    expected = dev.fit.guard(leap, supplied)
    raw = (leap + 2 * supplied.astype("B")).tobytes()
    cmd, env = pulse.java_command(
        root, cp, "ImpulseCheck", len(raw) // pulse.TICKS, "guard", egl=True
    )
    reply = subprocess.check_output(cmd, input=raw, env=env)
    if reply != expected.astype("B").tobytes():
        raise ValueError("Height stability guard parity")
    return np.swapaxes((mask & 111) | (16 * expected.astype("B")), -1, -2)


def parity(work, sdk, source, target):
    row = min(cache.known("dev"), key=lambda r: r["bytes"])
    expected, _, stable = load(source, row)
    raw = dev.OUTPUT.read_bytes()
    a, b, c, _ = dev.apply(expected, raw)
    with TemporaryDirectory(dir=work) as r:
        root = Path(r)
        sha, cp = compile_at(root, sdk)
        release.verify(root, cp, True)
        z = observe(root, cp, row)
        probes = support_probe(root, cp, z, stable)
    for name, reference in (
        ("base", "repeat"),
        ("fresh", "fresh"),
        ("camera", "camera"),
        ("look", "look"),
    ):
        if not np.array_equal(z[name], expected[reference]):
            raise ValueError("Trajectory mismatch", name)
    for name, action in zip(M[1:], (a, b, c), strict=True):
        if not np.array_equal(z[name], (action @ (1 << np.arange(7))).astype("B")):
            raise ValueError("Inference mismatch", name)
    removed = int((z["pulse"] != z["impulse"]).sum())
    print("Parity", len(z), removed, sha, flush=True)
    if not removed:
        raise ValueError("No sparse correction observed")
    dump(
        target,
        {
            "jar": sha,
            "weights": cache.sha(raw),
            "episode": row["episode"],
            "windows": len(z),
            "scheduled": z.size,
            "veto": removed,
            "static_guard_masks": z["guard"].size,
            "stable_guard_masks": probes.size,
            "errors": 0,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "sdk", "cache", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    parity(args.work, args.sdk, args.cache, args.output)
