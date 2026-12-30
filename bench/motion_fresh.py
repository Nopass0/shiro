"""Compare the actual two JAR sources through GL at nine input schedules."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench.motion_cadence import SOURCES, TICKS, as_keys, dump, index
from bench.motion_coach import summarize
from bench.motion_lease import REPORT as PRIOR
from bench.motion_lease import sha, timings
from bench.personal_timing_report import compare, paired_counts
from scripts.motion_fresh import BASE, SOURCE, TIMING, compile_at, java_command, motion
from scripts.vpt_stream import REV, SPLIT, actions, scan, split, video

# Only split.csv and TAR member headers were read prior to locking.
TARGETS = [
    ("c07/11272", 171, 658369024, 659189760, 100426254),
    ("c08/00917", 16, 786639360, 787276800, 82551155),
    ("c08/02958", 41, 255946240, 256778240, 38039128),
    ("c10/00807", 8, 582601728, 582777344, 12312129),
]
RATES = {
    "20": [1],
    "16": [1, 1, 1, 2],
    "13.33": [1, 2],
    "10": [2],
    "8": [2, 3],
    "6.67": [3],
    "5": [4],
    "4": [5],
    "mixed": [1, 2, 1, 4, 1, 3, 1, 1, 2, 2, 3, 1, 2, 1, 4],
}
FRESH = "e50a3322f4b535987f3bb0d57a48d7acecf0aaa2b035bcf83e165fa705af7261"
HELPER = Path("bench/FreshReplay.java")
LOCK = Path("reports/motion-fresh-freeze.json")
REPORT = Path("reports/motion-fresh.json")
REC = np.dtype(
    [
        ("age", ">i4"),
        ("live", ">i4"),
        ("base", ">i4"),
        ("look", ">f4", (2,)),
        ("fresh", ">i4"),
        ("camera", ">f4", (2,)),
        ("ns", ">i8", (2,)),
    ]
)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def previous():
    return [row for _, row in index(SOURCES).values()] + json.loads(PRIOR.read_bytes())[
        "episodes"
    ]


def targets():
    data = {
        e: {
            "episode": e,
            "group": e[:3],
            "fold": "test",
            "shard": s,
            "offset": o,
            "start": t,
            "bytes": n,
        }
        for e, s, o, t, n in TARGETS
    }
    if len(data) != 4 or set(data) & {r["episode"] for r in previous()}:
        raise ValueError("reused clip")
    if max(r["bytes"] for r in data.values()) > 110_000_000:
        raise ValueError("temporary storage")
    return data


def protocol():
    files = [
        HELPER,
        Path("bench/motion_fresh.py"),
        Path("scripts/motion_fresh.py"),
        Path("bench/motion_lease.py"),
        Path("bench/motion_coach.py"),
        Path("bench/motion_early.py"),
        Path("bench/personal_timing_report.py"),
        Path("bench/train_motion.py"),
        Path("scripts/vpt_stream.py"),
        Path("scripts/motion.py"),
        Path("scripts/minecraft.py"),
        SOURCE.relative_to(Path.cwd()),
        PRIOR,
        *SOURCES.values(),
        *(
            motion.TESTS.relative_to(Path.cwd()) / (name + ".java")
            for name in ("Offscreen", "Bridge", "FreshPixels")
        ),
    ]
    return {
        "base": TIMING,
        "fresh": FRESH,
        "publisher_revision": REV,
        "split": SPLIT,
        "files": {p.as_posix(): sha(p) for p in files},
        "targets": targets(),
        "intervals": RATES,
        "rule": "Rate passes when Fresh improves key F1, triple F1 and utility, without additional idle errors. Primary endpoints: 10, 5 and mixed. At 4 Hz the fourth repeat must cancel every attempt.",
        "scope": "Proposals through the JAR capture code including GL readback, before Trial or actual input. No outcomes of game play.",
    }


def expected(n):
    age = np.zeros((n, len(RATES), TICKS), dtype=np.int32)
    for seg in range(n):
        for k, p in enumerate(RATES.values()):
            t = 0
            i = 7 * seg
            while t < TICKS:
                length = p[i % len(p)]
                age[seg, k, t : t + length] = np.arange(min(length, TICKS - t))
                t += length
                i += 1
    return age


def verify(z):
    if not len(z) or z.dtype != REC or z.shape != (len(z), len(RATES), TICKS):
        raise ValueError("telemetry")
    if not all(np.isfinite(z[f]).all() for f in REC.names) or (z["ns"] < 0).any():
        raise ValueError("nonfinite")
    age = z["age"]
    if (age[..., 0] != 0).any() or (age < expected(len(z))).any():
        raise ValueError("missing observation")
    if ((age[..., 1:] > 0) & (age[..., 1:] != age[..., :-1] + 1)).any():
        raise ValueError("bad age increment")
    if (z["live"] & ~3).any() or (z["live"][..., 1:] & ~z["live"][..., :-1]).any():
        raise ValueError("unexpected re-arm")
    for bit, mask, mouse in ((1, "base", "look"), (2, "fresh", "camera")):
        invalid = (z["live"] & bit) == 0
        if bit == 2:
            if np.any((~invalid) & (age >= 4)):
                raise ValueError("late stop")
            invalid |= age > 0
        if (z[mask] & ~127).any() or z[mask][invalid].any() or z[mouse][invalid].any():
            raise ValueError("invalid action")
        if z[mask][..., 0].any() or z[mouse][..., 0, :].any():
            raise ValueError("warm reset")
    identical = np.cumsum(age > 0, axis=-1) == 0
    if not np.array_equal(
        z["base"][identical], z["fresh"][identical]
    ) or not np.array_equal(z["look"][identical], z["camera"][identical]):
        raise ValueError("changed before first duplicate")


def collect_one(pub, row, work, root, cp, folds):
    saved = work / (sha(LOCK)[:12] + "-" + pub.replace("/", "-") + ".npz")
    if not saved.exists():
        meta, raw = scan(row["group"], row["shard"], folds, row["offset"])
        if (
            any(meta[k] != v for k, v in row.items())
            or not TICKS <= meta["count"] <= 20000
        ):
            raise ValueError("split/offset")
        with TemporaryDirectory(dir=work) as folder:
            file = Path(folder) / "one.mp4"
            out = Path(folder) / "ticks.bin"
            meta["sha256"] = video(meta, file)
            if file.stat().st_size != row["bytes"]:
                raise ValueError("size")
            decoder = [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-threads",
                "1",
                "-i",
                str(file),
                "-an",
                "-filter_threads",
                "1",
                "-vf",
                "scale=128:72:flags=area,format=rgb24",
                "-fps_mode",
                "passthrough",
                "-threads",
                "1",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
            cmd, env = java_command(
                root, cp, "FreshReplay", meta["count"], out, egl=True
            )
            with subprocess.Popen(decoder, stdout=subprocess.PIPE) as proc:
                try:
                    subprocess.run(cmd, stdin=proc.stdout, env=env, check=True)
                finally:
                    proc.stdout.close()
            if proc.returncode:
                raise RuntimeError("decoder")
            z = np.fromfile(out, REC).reshape(meta["count"] // TICKS, len(RATES), TICKS)
        verify(z)
        with saved.open("xb") as stream:
            np.savez_compressed(
                stream,
                z=z,
                trace=digest(z.tobytes()),
                meta=json.dumps(meta),
                labels=np.frombuffer(raw, "B"),
            )
    with np.load(saved, allow_pickle=False) as f:
        z, meta, raw = f["z"], json.loads(str(f["meta"])), f["labels"].tobytes()
        if (
            digest(z.tobytes()) != str(f["trace"])
            or digest(raw) != meta["actions_sha256"]
        ):
            raise ValueError("cache hash")
        if (
            any(meta[k] != v for k, v in row.items())
            or len(z) != meta["count"] // TICKS
        ):
            raise ValueError("cache identity")
    verify(z)
    return z, meta, raw


def evaluate(data, y, ids):
    # Every episode starts its own schedule and JVM. Score cancelled tails as idle.
    if any(
        len(z) * TICKS != len(labels) * TICKS for z, labels in zip(data, y, strict=True)
    ):
        raise ValueError("size mismatch")
    for z in data:
        verify(z)
    z = np.concatenate(data, dtype=REC)
    truth = np.concatenate(y)
    schedule = np.concatenate([expected(len(row)) for row in data])
    warm = np.concatenate([np.arange(len(row)) >= 2 for row in data])
    results = {}
    for j, k in enumerate(RATES):
        r = z[:, j]
        m = {
            "scheduled_hz": round(float((schedule[:, j] == 0).mean() * 20), 6),
            "distinct_hz": round(float((r["age"] == 0).mean() * 20), 6),
            "repeat_ticks": int(np.sum(r["age"] > 0)),
        }
        c = {}
        for n, (mask, cam) in enumerate((("base", "look"), ("fresh", "camera"))):
            movement = as_keys(r[mask])
            m[mask] = summarize(movement, r[cam], truth, ids)
            c[mask] = paired_counts(movement, r[cam], truth, ids)
            active = (r["live"] & (1 << n)) != 0
            observed = warm[:, None] & active
            m[mask]["cancelled_segments"] = int((~active).any(1).sum())
            m[mask]["cancelled_ticks"] = int((~active).sum())
            m[mask]["latency"] = {
                "all": timings(r["ns"][..., n][observed]),
                "distinct": timings(r["ns"][..., n][observed & (r["age"] == 0)]),
                "repeat": timings(r["ns"][..., n][observed & (r["age"] > 0)]),
            }
        a, b = m["fresh"], m["base"]
        m["paired"] = compare(c["fresh"], c["base"])
        if k == "4":
            m["cancel_pass"] = a["cancelled_segments"] == len(z)
        elif k != "20":
            m["pass"] = bool(
                a["keys_f1"] > b["keys_f1"]
                and a["triple"][0] > b["triple"][0]
                and a["utility"] > b["utility"]
                and a["idle"][0] <= b["idle"][0]
            )
        results[k] = m
    return results


def run(work, sdk):
    if (
        protocol() != json.loads(LOCK.read_bytes())
        or digest(BASE.read_bytes()) != TIMING
    ):
        raise ValueError("changed protocol")
    work.mkdir(parents=True, exist_ok=True)
    folds = split()
    rows = []
    data = []
    labels = []
    with TemporaryDirectory(dir=work) as folder:
        root = Path(folder)
        jar, cp = compile_at(root, sdk, False, True, HELPER)
        if digest(jar.read_bytes()) != FRESH:
            raise ValueError("wrong Fresh build")
        for key, target in targets().items():
            print("reading", key, flush=True)
            if folds[key] != "test":
                raise ValueError("publisher")
            z, row, b = collect_one(key, target, work, root, cp, folds)
            data.append(z)
            rows.append(row)
            labels.append(b)
    audit = previous() + rows
    if any(
        len({r[k] for r in audit}) != len(audit)
        for k in ("episode", "actions_sha256", "sha256")
    ):
        raise ValueError("reused recording")
    ys = []
    for row, b in zip(rows, labels, strict=True):
        y, a = actions(b)
        if len(y) != row["count"]:
            raise ValueError("labels")
        row.update(axis_agreement=a, windows=len(y) // TICKS)
        ys.append(y[: row["windows"] * TICKS].reshape(-1, TICKS, 11))
    ids = np.repeat(list(targets()), list(map(len, ys)))
    rates = evaluate(data, ys, ids)
    return {
        "locked": sha(LOCK),
        "rows": rows,
        "rates": rates,
        "windows": len(ids),
        "ticks": len(ids) * TICKS,
        "primary_pass": all(rates[k]["pass"] for k in ("10", "5", "mixed"))
        and rates["4"]["cancel_pass"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--work", type=Path)
    p.add_argument("--sdk", type=Path)
    p.add_argument("--out", type=Path, default=REPORT)
    a = p.parse_args()
    if a.freeze:
        dump(LOCK, protocol())
    else:
        if not a.work or not a.sdk or a.out.exists():
            p.error("supply work, sdk and new output")
        report = run(a.work, a.sdk)
        dump(a.out, report)
        print(report["primary_pass"], report["ticks"])


if __name__ == "__main__":
    main()
