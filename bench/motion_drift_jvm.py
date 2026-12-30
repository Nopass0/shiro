"""Isolated GL replay and Python parity on known development videos only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_drift as drift
from bench import motion_drift_fit as fit
from bench import motion_impulse_cache as source
from bench.motion_pulse_cache import JAVA as PULSE
from bench.motion_pulse_cache import RATES, TICKS, sha
from bench.personal_timing_report import dump
from scripts import motion_drift as release
from scripts.vpt_stream import KEYS

JAVA = (Path("bench/DriftReplay.java"), PULSE, Path("bench/FreshReplay.java"))
WORK = Path("reports/motion-drift-parity.json")
RECORD = np.dtype(
    [
        ("age", "i1"),
        ("fresh", "u1"),
        ("camera", ">f4", (2,)),
        ("drift", ">f4", (2,)),
        ("guard", "u1"),
        ("ns", ">i4", (2,)),
    ]
)
PAIR = 2 * TICKS + 20


def compile_at(root, sdk):
    jar, cp = release.compile_at(root, sdk, egl=True, scenarios=JAVA)
    release.verify(root, cp, True)
    return sha(jar.read_bytes()), cp


def check(z):
    if z.dtype != RECORD or not len(z) or z.shape != (len(z), len(RATES), TICKS):
        raise ValueError("Drift telemetry")
    age = z["age"]
    if (
        np.any(age > 3)
        or np.any(age < -1)
        or np.any((age[..., 1:] > 0) & (age[..., 1:] != age[..., :-1] + 1))
        or np.any((age[..., 1:] >= 0) & (age[..., :-1] < 0))
        or np.any(age[:, 4, 4:] >= 0)
        or np.any(z["ns"] < 0)
        or np.any(z["fresh"] > 127)
    ):
        raise ValueError("Observation sequence")
    for name in ("camera", "drift", "fresh", "guard"):
        u = z[name]
        if not np.isfinite(u).all() or u[:, :, 0].any():
            raise ValueError("Nonzero or invalid at arming")
        if u[age != 0].any():
            raise ValueError("Stale motion")
    if np.any(abs(z["camera"]) > np.array([9, 14])):
        raise ValueError("Camera range")
    drift.validate(z["camera"], z["drift"])
    if not np.array_equal(z["guard"], fit.guarded(z)):
        raise ValueError("Jump guard")


def support(raw, count):
    """Serialize ONLY support key masks. No queries, mouse, attack or use."""
    lines = raw.splitlines()
    if len(lines) != count or count < PAIR:
        raise ValueError("Support partition")
    keys = bytearray()
    for start in range(0, count - PAIR + 1, PAIR):
        for line in lines[start : start + TICKS]:
            row = json.loads(line)
            values = [row.get(k, 0) for k in KEYS[:7]]
            if any(v not in (0, 1) for v in values):
                raise ValueError("Not a movement button")
            keys.append(sum(int(v) << i for i, v in enumerate(values)))
    return keys


def replay(root, cp, path, output, count, labels=None):
    args = [] if labels is None else [labels]
    cmd, env = release.fresh.java_command(
        root, cp, "DriftReplay", count, output, *args, egl=True
    )
    source.cache.pipe(path, cmd, env)
    n = count // (TICKS if labels is None else PAIR)
    versions = 1 if labels is None else 2
    result = np.fromfile(output, RECORD).reshape(n, len(RATES), versions, TICKS)
    output.unlink()
    for i in range(versions):
        check(result[:, :, i])
    if versions == 2 and not np.array_equal(
        result[:, :, 0]["age"], result[:, :, 1]["age"]
    ):
        raise ValueError("Different observations for matched lesson")
    return result


def observe(root, cp, row, raw):
    with TemporaryDirectory(dir=root) as d:
        path = Path(d) / "one.mp4"
        output = Path(d) / "pred.bin"
        row["sha256"] = source.cache.video(row, path)
        if path.stat().st_size != row["bytes"]:
            raise ValueError("Wrong file length")
        # The primary JVM terminates before a single button is unpacked.
        first = replay(root, cp, path, output, row["count"])[:, :, 0]
        labels = Path(d) / "prior.keys"
        labels.write_bytes(support(raw, row["count"]))
        second = replay(root, cp, path, output, row["count"], labels)
    return first, second


def parity(root, sdk, cache, output):
    cfg = json.loads(drift.DEV.read_bytes())
    if cfg["weights"] != sha(drift.WEIGHTS.read_bytes()):
        raise ValueError("Weight binding")
    weights = drift.decode(drift.WEIGHTS.read_bytes())
    row = min(source.cache.known("dev"), key=lambda r: r["bytes"])
    ref, _ = source.cache.load(cache, row)
    meta, raw = source.cache.scan(
        row["group"], row["shard"], source.cache.split(), row["offset"]
    )
    if any(row.get(k) != v for k, v in meta.items()):
        raise ValueError("Unpinned rehearsal")
    with TemporaryDirectory(dir=root) as d:
        folder = Path(d)
        digest, cp = compile_at(folder, sdk)
        first, second = observe(folder, cp, row, raw)
    for field in ("age", "fresh", "camera"):
        if not np.array_equal(ref[field], first[field]):
            raise ValueError("Wrong reference", field)
    a = drift.correct(ref, weights)
    b = first["drift"].astype("f")
    err = float(np.abs(a - b).max())
    changed = np.any(first["camera"] != b, axis=-1)
    lessons = int(
        np.count_nonzero(second[:, :, 0]["guard"] != second[:, :, 1]["guard"])
    )
    if (
        not np.array_equal(drift.sign(a), drift.sign(b))
        or err >= 0.001
        or not all(changed[:, :4].any((0, 2)))
        or lessons == 0
    ):
        raise ValueError("JVM divergence or empty probe", err, lessons)
    report = {
        "episode": row["episode"],
        "jar": digest,
        "weights": cfg["weights"],
        "max_abs_degrees": err,
        "direction_mismatches": 0,
        "buttons_changed_by_corrector": 0,
        "checks": first.size,
        "window_ticks": first.shape[0] * TICKS,
        "changes_by_rate": dict(zip(RATES, changed.sum((0, 2)).tolist())),
        "support_queries": len(second),
        "lesson_guard_changes_all_rates": lessons,
    }
    print(report, flush=True)
    dump(output, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "sdk", "cache", "report"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    parity(a.work, a.sdk, a.cache, a.report)
