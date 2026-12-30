"""Independent repeat-frame trial, limited to four precommitted VPT streams."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench.motion_cadence import (
    FLAGS,
    JAVA,
    MOD,
    RATES,
    SOURCES,
    TICKS,
    TIMING,
    WEIGHTS,
    as_keys,
    digest,
    dump,
    fingerprint,
    index,
    schedule,
)
from bench.motion_coach import summarize
from bench.personal_timing_report import compare, paired_counts
from scripts.minecraft import compile_sources
from scripts.vpt_stream import REV, SPLIT, actions, scan, split, video

# Only the published split and TAR member headers were read before the lock.
# episode, shard, actions header offset, MP4 payload offset and length.
FRESH = [
    ("c07/03381", 58, 396887552, 397762048, 128046446),
    ("c08/03474", 48, 296273408, 297051136, 67631470),
    ("c09/04045", 81, 581527552, 582426624, 145938584),
    ("c10/00806", 8, 528389120, 529282048, 52826313),
]
WRAPPER = Path("bench/MotionLease.java")
RUNNER = Path("bench/LeaseReplay.java")
LOCK = Path("reports/motion-lease-freeze.json")
REPORT = Path("reports/motion-lease.json")
FIX = Path("reports/motion-lease-aggregation.json")
SOURCES_JAVA = [JAVA, WRAPPER, RUNNER]
REC = np.dtype(
    [
        ("age", ">i4"),
        ("repeat", ">i4"),
        ("look", ">f4", (2,)),
        ("source", ">i4"),
        ("fresh", ">f4", (2,)),
        ("lease", ">i4"),
        ("mouse", ">f4", (2,)),
        ("ns", ">i8", (2,)),
    ]
)


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def targets():
    known = index(SOURCES)
    rows = {
        name: {
            "episode": name,
            "group": name[:3],
            "shard": shard,
            "offset": offset,
            "start": start,
            "bytes": size,
            "fold": "test",
        }
        for name, shard, offset, start, size in FRESH
    }
    if (
        len(rows) != 4
        or set(rows) & known.keys()
        or len({r["group"] for r in rows.values()}) != 4
    ):
        raise ValueError("invalid or known recordings")
    if sum(r["bytes"] for r in rows.values()) > 400_000_000:
        raise ValueError("transfer budget")
    return rows


def protocol():
    from bench.motion_cadence import LOCK as first

    if fingerprint() != json.loads(first.read_bytes()):
        raise ValueError("first experiment changed")
    return {
        "first": sha(first),
        "sha256": {
            p.as_posix(): sha(p) for p in [Path("bench/motion_lease.py"), *SOURCES_JAVA]
        },
        "revision": REV,
        "split_sha256": SPLIT,
        "timing_jar": TIMING,
        "head": digest(WEIGHTS),
        "targets": targets(),
        "acceptance": {
            "each_of": ["10", "5", "mixed"],
            "higher_than_repeat": ["keys_f1", "triple_f1"],
            "idle_not_above_repeat": True,
            "utility_not_below_neutral": True,
            "additional_constraints": "All stale rotation zero, subset of previous keys only, all keys released by second repeat, cancellation by fourth or 200 ms.",
        },
    }


def jvm(classes, n):
    return [
        "java",
        *FLAGS,
        "-cp",
        os.pathsep.join([str(MOD), str(classes)]),
        "dev.shiro.motion.LeaseReplay",
        str(WEIGHTS),
        str(n),
    ]


def infer(movie, n, classes):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-i",
        str(movie),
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
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as decoder:
        try:
            b = subprocess.check_output(jvm(classes, n), stdin=decoder.stdout)
        finally:
            decoder.stdout.close()
    if decoder.returncode:
        raise RuntimeError("video decoder failed")
    return np.frombuffer(b, REC).reshape(n // TICKS, 4, TICKS)


def verify(z):
    if z.dtype != REC or z.shape != (len(z), 4, TICKS) or not len(z):
        raise ValueError("bad telemetry")
    if not all(np.isfinite(z[k]).all() for k in REC.names) or np.any(z["ns"] < 0):
        raise ValueError("timing or nonfinite")
    for key in ("lease", "source", "repeat"):
        if (z[key] & ~127).any() or z[key][..., 0].any():
            raise ValueError("bad key or non-neutral reset")
    age = z["age"]
    if np.any((age < -1) | (age > 3)) or np.any(age[..., 0] > 0):
        raise ValueError("bad observed age")
    if np.any((age[..., 1:] > 0) & (age[..., 1:] != age[..., :-1] + 1)):
        raise ValueError("skipped an age")
    if np.any((age[..., 1:] >= 0) & (age[..., :-1] < 0)):
        raise ValueError("re-armed without consent")
    if np.any((schedule(len(z)) > 0) & (age == 0)):
        raise ValueError("fresh action in scheduled gap")
    if (z["mouse"][age != 0] != 0).any() or z["lease"][(age < 0) | (age > 1)].any():
        raise ValueError("stale command escaped deadline")
    if np.any(
        z["lease"][..., 1:][age[..., 1:] == 1]
        & ~z["lease"][..., :-1][age[..., 1:] == 1]
    ):
        raise ValueError("stale key")
    for key, target in (("source", "lease"), ("fresh", "mouse")):
        if not np.array_equal(z[key][age == 0], z[target][age == 0]):
            raise ValueError("fresh output changed")
        sel = age[..., 1:] > 0
        if not np.array_equal(z[key][:, :, 1:][sel], z[key][:, :, :-1][sel]):
            raise ValueError("source changed without new image")
    for k in ("look", "fresh", "mouse"):
        if (z[k][..., 0, :] != 0).any():
            raise ValueError("rotation after reset")


def observation(work, classes, expected, folds):
    # A short-lived raw annotation block is only parsed after all JVM trials.
    p = work / (sha(LOCK)[:16] + "-" + expected["episode"].replace("/", "-") + ".npz")
    if not p.exists():
        row, b = scan(expected["group"], expected["shard"], folds, expected["offset"])
        if (
            any(row[k] != v for k, v in expected.items())
            or not TICKS <= row["count"] <= 20000
        ):
            raise ValueError("wrong recording")
        with TemporaryDirectory(dir=work) as tmp:
            movie = Path(tmp) / "one.mp4"
            row["sha256"] = video(row, movie)
            if row["bytes"] != movie.stat().st_size or digest(movie) != row["sha256"]:
                raise ValueError("incomplete recording")
            z = infer(movie, row["count"], classes)
        verify(z)
        with p.open("xb") as output:
            np.savez_compressed(
                output,
                row=json.dumps(row),
                inputs=np.frombuffer(b, "B"),
                z=z,
                cmd=hashlib.sha256(z.tobytes()).hexdigest(),
            )
    with np.load(p, allow_pickle=False) as f:
        z, b, row = f["z"], f["inputs"].tobytes(), json.loads(str(f["row"]))
        if (
            any(row[k] != v for k, v in expected.items())
            or hashlib.sha256(b).hexdigest() != row["actions_sha256"]
        ):
            raise ValueError("action data changed")
        if (
            hashlib.sha256(z.tobytes()).hexdigest() != str(f["cmd"])
            or len(z) != row["count"] // TICKS
        ):
            raise ValueError("evidence changed")
    verify(z)
    return z, b, row


def alternatives(z):
    yield "repeat", z["repeat"], z["look"]
    visible = z["age"] == 0
    yield "neutral", np.where(visible, z["source"], 0), z["mouse"]
    yield "one", np.where(visible | (z["age"] == 1), z["source"], 0), z["mouse"]
    yield "lease", z["lease"], z["mouse"]


def timings(a):
    if not a.size:
        return None
    return {
        "n": a.size,
        "over_50ms": int((a > 50_000_000).sum()),
        "mean_us": round(float(a.mean()) / 1000, 3),
        "p50_p95_p99_max_us": (
            np.quantile(a, [0.5, 0.95, 0.99, 1], method="inverted_cdf") / 1000
        )
        .round(3)
        .tolist(),
    }


def evaluate(z, truth, ids):
    # The pattern in LeaseReplay.java restarts at segment zero for every movie.
    sizes = [(ids == name).sum() for name in dict.fromkeys(ids)]
    if not np.array_equal(ids, np.repeat(list(dict.fromkeys(ids)), sizes)):
        raise ValueError("episodes must be contiguous")
    for episode in np.split(z, np.cumsum(sizes)[:-1]):
        verify(episode)
    expected = np.concatenate([schedule(n) for n in sizes])
    rates = {}
    for j, rate in enumerate(RATES):
        r = z[:, j]
        age = r["age"]
        counts = {}
        metrics = {}
        for arm, mask, look in alternatives(r):
            keys = as_keys(mask)
            metrics[arm] = summarize(keys, look, truth, ids)
            counts[arm] = paired_counts(keys, look, truth, ids)
        lease, old = metrics["lease"], metrics["repeat"]
        warm = np.concatenate(
            [np.arange((ids == name).sum()) >= 2 for name in dict.fromkeys(ids)]
        )
        measured = r["ns"][warm, :, 1]
        a = age[warm]
        info = {
            "metrics": metrics,
            "ticks_at_age_minus_one_to_three": np.bincount(
                age.ravel().astype(int) + 1, minlength=5
            ).tolist(),
            "cancelled_segments": int((age < 0).any(1).sum()),
            "observed_hz": round(float((age == 0).mean() * 20), 5),
            "schedule_hz": round(float((expected[:, j] == 0).mean() * 20), 5),
            "released_key_ticks": int(((age == 1) & (r["lease"] != r["source"])).sum()),
            "timing": {
                "lease": timings(measured),
                "fresh": timings(measured[a == 0]),
                "repeat": timings(measured[a > 0]),
                "blind": timings(r["ns"][warm, :, 0]),
            },
        }
        if j:
            info["pass"] = bool(
                lease["triple"][0] > old["triple"][0]
                and lease["keys_f1"] > old["keys_f1"]
                and lease["idle"][0] <= old["idle"][0]
                and lease["utility"] >= metrics["neutral"]["utility"]
            )
            info["paired_intervals"] = {
                f"lease_minus_{k}": compare(counts["lease"], counts[k])
                for k in ("repeat", "one")
            }
        rates[rate] = info
    return rates


def check_protocol():
    # Preserve the original registration, with one explicit post-collection
    # correction to the Python aggregator only. The JVM trial is untouched.
    registration = json.loads(LOCK.read_bytes())
    patch = json.loads(FIX.read_bytes())
    name = "bench/motion_lease.py"
    if (
        patch["freeze_sha256"] != sha(LOCK)
        or registration["sha256"][name] != patch["before"]
    ):
        raise ValueError("wrong registration")
    registration["sha256"][name] = patch["after"]
    if registration != protocol():
        raise ValueError("changed experiment")


def run(work):
    check_protocol()
    if digest(MOD) != TIMING:
        raise ValueError("changed experiment")
    work.mkdir(exist_ok=True, parents=True)
    folds = split()
    data = []
    info = []
    refs = []
    with TemporaryDirectory(dir=work) as directory:
        compile_sources(SOURCES_JAVA, Path(directory), [MOD])
        for name, target in targets().items():
            if folds[name] != "test":
                raise ValueError("publisher split")
            print(name, "RGB replay", flush=True)
            z, b, row = observation(work, directory, target, folds)
            data.append(z)
            refs.append(b)
            info.append(row)
    used = [row for _, row in index(SOURCES).values()] + info
    if not all(
        len({r[k] for r in used}) == len(used)
        for k in ("episode", "actions_sha256", "sha256")
    ):
        raise ValueError("non-independent sample")
    labels = []
    for row, b in zip(info, refs, strict=True):
        y, agreement = actions(b)
        if len(y) != row["count"]:
            raise ValueError("labels")
        row.update(axis_agreement=agreement, windows=len(y) // TICKS)
        labels.append(y[: row["windows"] * TICKS].reshape(-1, TICKS, 11))
    ids = np.repeat(list(targets()), list(map(len, labels)))
    rates = evaluate(np.concatenate(data, dtype=REC), np.concatenate(labels), ids)
    return {
        "freeze_sha256": sha(LOCK),
        "aggregation_sha256": sha(FIX),
        "episodes": info,
        "total_ticks": len(ids) * TICKS,
        "cancel_tests": 9 * len(ids),
        "rates": rates,
        "all_pass": all(rates[k]["pass"] for k in RATES[1:]),
        "java": subprocess.check_output(
            ["java", "-version"], stderr=subprocess.STDOUT, text=True
        ).splitlines()[0],
        "ffmpeg": subprocess.check_output(
            ["ffmpeg", "-version"], text=True
        ).splitlines()[0],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--output", type=Path, default=REPORT)
    a = p.parse_args()
    if a.freeze:
        dump(LOCK, protocol())
    else:
        if not a.work or a.output.exists():
            p.error("use a private work folder and new output")
        report = run(a.work)
        dump(a.output, report)
        print("passed", report["all_pass"], "ticks", report["total_ticks"])


if __name__ == "__main__":
    main()
