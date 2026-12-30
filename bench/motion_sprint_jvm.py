"""A paired Windows-mod test on Mesa. Read only known development data here."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_drift_jvm as baseline
from bench import motion_sprint as fit
from bench.motion_drift_fit import guarded
from bench.motion_impulse_cache import cache
from bench.personal_timing_report import dump
from scripts import motion_sprint as release

PARITY = Path("reports/motion-sprint-parity.json")
JAVA = (*baseline.JAVA, Path("bench/SprintReplay.java"))
MODEL = "135637181d9b440ae9400ad9a23241eef807f8e928d9762799faaa4856b33450"
KNOWN = ("c10/02662", "c10/00210")
RECORD = np.dtype(
    [
        ("age", "i1"),
        ("fresh", "u1"),
        ("base", "u1"),
        ("new", "u1"),
        ("camera", ">f4", (2,)),
        ("score", ">f4"),
        ("mass", ">f4"),
        ("ns", ">i4", (2,)),
    ]
)
T = cache.TICKS
WIDTH = baseline.PAIR


def compile_at(root, sdk):
    jar, cp = release.compile_at(root, sdk, egl=True, scenarios=JAVA)
    if cache.sha(jar.read_bytes()) != MODEL:
        raise ValueError("Unexpected build")
    release.verify(root, cp, True)
    return cp


def cut(z, support):
    if len(support) != len(z) * T:
        raise ValueError("Wrong lesson length")
    keys = np.frombuffer(support, dtype="u1").reshape(-1, T)
    if np.any(keys > 127):
        raise ValueError("Not a movement button")
    n = (keys[:, 1:] & 1).sum(1)
    r = (keys & 32).sum(1)
    mass = z["mass"][:, 0, 1, 0]
    if not np.all(
        (z["mass"][:, :, 1] == mass[:, None, None]) & (z["mass"][:, :, 0] == 0)
    ):
        raise ValueError("Support drift")
    if not np.isfinite(mass).all() or np.any((mass < 0) | (mass > 159)):
        raise ValueError("Support out of range")
    return fit.threshold(json.loads(fit.DEV.read_bytes())["compiled"], n, r, mass)


def check(z, support):
    if z.dtype != RECORD or not len(z) or z.shape != (len(z), len(cache.RATES), 2, T):
        raise ValueError("Bad paired telemetry")
    age = z["age"]
    if (
        np.any((age > 3) | (age < -1))
        or np.any(age[:, :, 0] != age[:, :, 1])
        or np.any((age[..., 1:] > 0) & (age[..., 1:] != age[..., :-1] + 1))
        or np.any((age[..., 1:] >= 0) & (age[..., :-1] < 0))
        or np.any(age[:, 4, :, 4:] >= 0)
        or np.any(z["ns"] < 0)
        or np.any(z["fresh"] > 127)
        or np.any(abs(z["camera"]) > np.array([9, 14]))
    ):
        raise ValueError("Schedule or range")
    for field in ("fresh", "base", "new", "camera"):
        u = z[field]
        if not np.isfinite(u).all() or u[age != 0].any() or u[:, :, :, 0].any():
            raise ValueError("Stale action")
    if not np.isfinite(z["score"]).all():
        raise ValueError("Invalid model output")
    limit = cut(z, support)
    expected = z["base"].copy()
    expected[:, :, 1][z["score"][:, :, 1] < limit[:, None, None]] &= 95
    if not np.array_equal(expected, z["new"]):
        raise ValueError("Different sprint filter")
    for variant in (0, 1):
        if not np.array_equal(guarded(z[:, :, variant]), z["base"][:, :, variant]):
            raise ValueError("Different movement guard")
    return limit


def observe(root, cp, row, raw, *, compare=False):
    support = baseline.support(raw, row["count"])
    with TemporaryDirectory(dir=root) as d:
        movie = Path(d) / "one.mp4"
        output = Path(d) / "telemetry.bin"
        labels = Path(d) / "support.keys"
        row["sha256"] = cache.video(row, movie)
        if movie.stat().st_size != row["bytes"]:
            raise ValueError("Truncated video")
        labels.write_bytes(support)
        cmd, env = release.fresh.java_command(
            root,
            [*cp, root / release.fresh.JAR],
            "SprintReplay",
            row["count"],
            output,
            labels,
            egl=True,
        )
        cache.pipe(movie, cmd, env)
        z = np.fromfile(output, RECORD).reshape(
            row["count"] // WIDTH, len(cache.RATES), 2, T
        )
        output.unlink()
        check(z, support)
        if compare:
            old = root / release.drift.JAR
            fresh = root / release.fresh.JAR
            if (
                cache.sha(old.read_bytes()) != release.v3.KNOWN
                or cache.sha(fresh.read_bytes()) != release.v3.v2.KNOWN
            ):
                raise ValueError("Baseline build changed")
            # A second JVM runs the unmodified JAR, including the original Lesson.
            before = baseline.replay(
                root, [old, fresh, *cp[1:]], movie, output, row["count"], labels
            )
            for key, ref in (
                ("age", "age"),
                ("base", "guard"),
                ("fresh", "fresh"),
                ("camera", "drift"),
            ):
                if not np.array_equal(z[key], before[ref]):
                    raise ValueError("Old runtime mismatch", key)
    return z


def parity(work, sdk):
    work.mkdir(exist_ok=True, parents=True)
    rows = {r["episode"]: r for r in cache.known("dev")}
    out = {}
    folds = cache.split()
    with TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp)
        cp = compile_at(root, sdk)
        for episode in KNOWN:
            row = rows[episode]
            meta, raw = cache.scan(row["group"], row["shard"], folds, row["offset"])
            if any(row[k] != v for k, v in meta.items()):
                raise ValueError("Changed source")
            z = observe(root, cp, meta, raw, compare=True)
            if meta["sha256"] != row["sha256"]:
                raise ValueError("Movie mismatch")
            target = cache.actions(raw)[0][: len(z) * WIDTH].reshape(len(z), WIDTH, 11)[
                :, -T:, 5
            ]
            removed = z["base"][:, :, 1] != z["new"][:, :, 1]
            out[episode] = {
                "pairs": len(z),
                "compared": z.size,
                "new_actions": 0,
                "camera_changes": 0,
                "removed": removed.sum((0, 2)).tolist(),
                "lost_true": (removed & target[:, None].astype(bool))
                .sum((0, 2))
                .tolist(),
            }
            print(episode, out[episode], flush=True)
    return {
        "jar": MODEL,
        "drift": release.v3.KNOWN,
        "exact_baseline": "All ages, raw and guarded keys and both camera axes against an unmodified Drift JVM",
        "python_gate_mismatches": 0,
        "cold_changes": 0,
        "test": out,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "sdk", "out"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    dump(a.out, parity(a.work, a.sdk))
