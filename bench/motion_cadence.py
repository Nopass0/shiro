"""Replay fresh RGB from one movie at a time through the shipped Timing JVM.

Observe pulses every 1, 2, 4 or a variable number of ticks. The predictor never
receives unrevealed frames, cached motion vectors, teacher actions or world state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench.motion_cadence_fit import TICKS, N, load_head
from bench.motion_coach import summarize
from bench.motion_study import index
from bench.personal_timing import BASE, SOURCES
from bench.personal_timing_java import FLAGS, digest
from bench.personal_timing_report import (
    REPLICATIONS,
    SEED,
    compare,
    dump,
    paired_counts,
)
from integrations.motion.check.ShiroMotionCheck import TIMING
from scripts.minecraft import compile_sources
from scripts.vpt_stream import REV, cache_path, video

DEV = ("c07/00478", "c07/14858", "c06/19002")
HELD = ("c08/00802", "c08/01861", "c09/02860", "c09/05049", "c10/00001", "c10/03921")
PATTERN = (1, 2, 1, 4, 1, 3, 1, 1, 2, 2, 3, 1, 2, 1, 4)
RATES = ("20", "10", "5", "mixed")
GUARDED = [0.60, 0.35, 0.40]
JAVA = Path("bench/Cadence.java")
MOD = Path("integrations/motion/build/shiro-motion-1.21.1-timing.jar")
WEIGHTS = Path("models/motion/cadence.bin")
TRAIN = Path("reports/motion-cadence-train.json")
LOCK = Path("reports/motion-cadence-freeze.json")
DEVELOPMENT = Path("reports/motion-cadence-dev.json")
FINAL = Path("reports/motion-cadence-test.json")
RECORD = np.dtype(
    [
        ("age", ">i4"),
        ("repeat", ">i4"),
        ("look", ">f4", (2,)),
        ("hold", ">i4"),
        ("sparse", ">f4", (2,)),
        ("expiry", ">i4"),
        ("proposal", ">f4", (2,)),
        ("ns", ">i8", (3,)),
        ("prob", ">f4", (4,)),
        ("input", ">f4", (N,)),
        ("future", ">f4", (12,)),
    ]
)


def select(dev):
    all_rows = index(SOURCES)
    split = DEV if dev else HELD
    if len(set(DEV + HELD)) != len(DEV) + len(HELD):
        raise ValueError("duplicate episode")
    rows = {ep: all_rows[ep][1] for ep in split}
    for ep, row in rows.items():
        if row["part"] != ("dev" if dev else "test") or row["episode"] != ep:
            raise ValueError("unexpected partition")
        if row["fold"] != ("train" if dev else "test"):
            raise ValueError("publisher split")
    return rows


def fingerprint():
    train = json.loads(TRAIN.read_bytes())
    if digest(WEIGHTS) != train["sha256"] or digest(BASE) != train["encoder"]:
        raise ValueError("wrong model")
    files = [
        JAVA,
        WEIGHTS,
        BASE,
        TRAIN,
        DEVELOPMENT,
        *SOURCES.values(),
        Path("models/motion/timing.bin"),
        Path("integrations/motion/src/dev/shiro/motion/Controller.java"),
        Path("integrations/motion/check/ShiroMotionCheck.py"),
        *[
            Path("bench", name + ".py")
            for name in (
                "motion_cadence_fit",
                "motion_cadence",
                "personal_timing",
                "personal_timing_java",
                "personal_timing_report",
                "motion_eval",
                "motion_study",
                "motion_coach",
                "motion_early",
                "react_cache",
                "train_motion",
            )
        ],
        Path("shira/motion.py"),
        Path("shira/optim.py"),
        Path("scripts/vpt_stream.py"),
        Path("scripts/minecraft.py"),
    ]

    def sha(p):
        if p.suffix in (".npz", ".bin"):
            return digest(p)
        return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    return {
        "timing_jar": TIMING,
        "files": {p.as_posix(): sha(p) for p in files},
        "publisher_revision": REV,
        "dev": list(DEV),
        "test": list(HELD),
        "rates_hz": list(RATES),
        "mixed_intervals": list(PATTERN),
        "window": TICKS,
        "paired_resamples": REPLICATIONS,
        "seed": SEED,
        "thresholds": json.loads(DEVELOPMENT.read_bytes())["thresholds"],
        "guarded_thresholds": GUARDED,
        "guarded_acceptance": "On each of 10, 5 and mixed: joint F1 > repeat, idle rate <= repeat, utility >= straight; no stale rotation and no fresh change.",
    }


def schedule(windows):
    age = np.empty((windows, 4, TICKS), np.int32)
    t = np.arange(TICKS)
    for j, period in enumerate((1, 2, 4)):
        age[:, j] = t % period
    for i in range(windows):
        pos = 0
        c = i * 7
        while pos < TICKS:
            delta = PATTERN[c % len(PATTERN)]
            age[i, 3, pos : pos + delta] = np.arange(min(TICKS - pos, delta))
            c += 1
            pos += delta
    return age


def expiry(rows, cut):
    """Independent reference. A released event stays released until a new frame."""
    threshold = np.array(cut, "f")
    if threshold.shape != (3,) or not np.all((0 <= threshold) & (threshold <= 1)):
        raise ValueError("thresholds")
    age = rows["age"]
    keys = rows["hold"].astype(np.int32)
    angles = rows["sparse"].astype("f")
    p = rows["prob"]
    yaw = np.where(angles[..., 1] < 0, p[..., 2], p[..., 3])
    remove = np.stack([p[..., 0], p[..., 1], yaw], -1) < threshold
    remove &= age[..., None] > 0
    # Accumulate suppressions since the last new observation, never across it.
    for i in (2, 3):
        remove[..., 1:, :] |= (age[..., 1:, None] == i) & remove[..., :-1, :]
    keys[remove[..., 0]] &= ~33  # sprint also needs forward
    keys[remove[..., 1]] &= ~16
    angles[..., 1][remove[..., 2]] = 0
    return keys, angles


def verify(rows, cut):
    n = len(rows)
    age = rows["age"]
    if not np.array_equal(age, schedule(n)):
        raise ValueError("visible frame schedule")
    if not all(np.isfinite(rows[name]).all() for name in rows.dtype.names):
        raise ValueError("nonfinite value")
    if (rows["ns"] < 0).any() or any(
        (rows[k] & ~127).any() for k in ("repeat", "hold", "expiry")
    ):
        raise ValueError("negative time or unbound key")
    if (rows["hold"][..., 0] != 0).any() or (rows["sparse"][..., 0, :] != 0).any():
        raise ValueError("cold start")
    for l, r in (("repeat", "hold"), ("look", "sparse")):
        if not np.array_equal(rows[l][:, 0], rows[r][:, 0]):
            raise ValueError("different baseline")
    idx = np.indices(age.shape)
    idx[-1] -= age
    for key in ("hold", "sparse", "input", "future"):
        if not np.array_equal(rows[key], rows[key][tuple(idx)]):
            raise ValueError("changed without observation")
    future = rows["future"].reshape(*age.shape, 3, 4)
    actual = rows["prob"]
    if actual[age == 0].any():
        raise ValueError("unexpected fresh prediction")
    for offset in (1, 2, 3):
        match = age == offset
        if not np.array_equal(actual[match], future[..., offset - 1, :][match]):
            raise ValueError("wrong horizon")
    fresh = age == 0
    pred = load_head(WEIGHTS.read_bytes())(rows["input"][fresh].astype("f"))
    error = float(np.max(np.abs(pred - future[fresh])))
    if error > 1e-5 or not np.isfinite(error):
        raise ValueError("JVM head parity")
    mask, mouse = expiry(rows, cut)
    if not np.array_equal(mask, rows["expiry"]) or not np.array_equal(
        mouse, rows["proposal"]
    ):
        raise ValueError("JVM expiry parity")
    return error


def command(folder, n, cut):
    return [
        "java",
        *FLAGS,
        "-cp",
        os.pathsep.join((str(MOD), str(folder))),
        "dev.shiro.motion.Cadence",
        str(WEIGHTS),
        str(n),
        *map(str, cut),
        "true",
    ]


def replay(movie, row, classes, cut):
    if digest(movie) != row["sha256"] or movie.stat().st_size != row["bytes"]:
        raise ValueError("video mismatch")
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
            data = subprocess.check_output(
                command(classes, row["count"], cut), stdin=decoder.stdout
            )
        finally:
            decoder.stdout.close()
    if decoder.returncode:
        raise RuntimeError("failed decode")
    return data


def observe(row, work, classes, local, cut):
    # Cache only per-tick controller outputs for this experiment. No RGB or ground truth.
    token = [digest(JAVA), TIMING, digest(WEIGHTS), row["sha256"], cut]
    key = hashlib.sha256(json.dumps(token).encode()).hexdigest()
    path = work / (key + ".npz")
    if not path.exists():
        with TemporaryDirectory(dir=work) as folder:
            file = Path(folder) / "movie.mp4"
            if local is None:
                video(row, file)
            else:
                file = local
            data = replay(file, row, classes, cut)
        r = parse(data, row["count"])
        verify(r, cut)
        with path.open("xb") as stream:
            np.savez_compressed(
                stream, observed=r, sha=hashlib.sha256(data).hexdigest()
            )
    with np.load(path, allow_pickle=False) as f:
        r = f["observed"]
        if hashlib.sha256(r.tobytes()).hexdigest() != str(f["sha"]):
            raise ValueError("cache corruption")
    return parse(r.tobytes(), row["count"])


def parse(data, n):
    return np.frombuffer(data, RECORD).reshape(n // TICKS, len(RATES), TICKS)


def reference(roots, row):
    paths = [cache_path(root, row["episode"]) for root in roots]
    found = [p for p in paths if p.is_file()]
    if len(found) != 1:
        raise ValueError(f"expected one action file: {paths}")
    with np.load(found[0], allow_pickle=False) as data:
        if json.loads(data["meta"].tobytes()) != row:
            raise ValueError("ground truth mismatch")
        # Cached x contains motion between adjacent frames and MUST NOT be used!
        y = data["y"] if "y" in data else data["actions"]
    if (
        y.shape != (row["count"], 11)
        or not np.isfinite(y).all()
        or not np.isin(y[:, :9], (0, 1)).all()
    ):
        raise ValueError("action labels")
    return y[: len(y) // TICKS * TICKS].reshape(-1, TICKS, 11).astype("f")


def collect(args, dev, cut):
    if digest(MOD) != TIMING:
        raise ValueError("expected the published Timing JAR")
    rows = select(dev)
    args.work.mkdir(parents=True, exist_ok=True)
    records = []
    info = {}
    with TemporaryDirectory(dir=args.work) as folder:
        compile_sources([JAVA], Path(folder), [MOD])
        for name, row in rows.items():
            print("reading", name, row["count"], flush=True)
            local = args.local if name == DEV[0] else None
            observed = observe(row, args.work, folder, local, cut)
            error = verify(observed, cut)
            info[name] = {
                "frames": row["count"],
                "windows": len(observed),
                "omitted_tail": row["count"] % TICKS,
                "fresh_observations": int((observed["age"] == 0).sum()),
                "maximum_head_error": error,
            }
            records.append(observed)
    labels = [reference(args.cache, r) for r in rows.values()]
    episodes = np.repeat(list(rows), list(map(len, labels)))
    return np.concatenate(records), np.concatenate(labels), episodes, info


def as_keys(mask):
    return ((mask[..., None] >> np.arange(9)) & 1).astype("f")


def choices(rows, cut):
    hold = rows["hold"].astype(np.int32)
    mouse = rows["sparse"].astype("f")
    age = rows["age"]
    yield "repeat", rows["repeat"].astype(np.int32), rows["look"].astype("f")
    yield "hold", hold, mouse
    yield (
        "neutral",
        np.where(age == 0, hold, 0),
        np.where(age[..., None] == 0, mouse, 0),
    )
    release = mouse.copy()
    release[age > 0] = 0
    yield "straight", hold, release
    yield "expiry", *expiry(rows, cut)
    # Separate bridge candidate. Never replay pitch / yaw on a stale observation.
    guarded, _ = expiry(rows, GUARDED)
    yield "guarded", guarded, release


def calibrate(obs, truth, names):
    """Maximize existing utility, weighted equally over the 3 reduced rates."""
    scores = []
    for cut in product(
        (0.0, 0.2, 0.35, 0.5), (0.0, 0.15, 0.30, 0.45), (0.0, 0.10, 0.20, 0.30, 0.40)
    ):
        values = []
        for j in range(1, len(RATES)):
            mask, mouse = expiry(obs[:, j], cut)
            metric = summarize(as_keys(mask), mouse, truth, names)
            values.append(metric["utility"])
        scores.append(
            {
                "thresholds": list(cut),
                "utility": values,
                "mean": round(sum(values) / len(values), 8),
            }
        )
    # Stable sort since thresholds are ascending. Zero is the ordinary hold.
    return sorted(scores, key=lambda r: r["mean"], reverse=True)


def costs(rows, names):
    # Exclude two cold windows in EACH episode for cost only.
    warm = np.concatenate(
        [np.arange((names == name).sum()) >= 2 for name in dict.fromkeys(names)]
    )
    a = rows[warm]
    active = a["age"] == 0
    repeated, sparse, head = np.moveaxis(a["ns"], -1, 0)
    adaptive = sparse + head

    def timing(x):
        if not len(x):
            return None
        return {
            "ticks": len(x),
            "mean": round(float(x.mean()) / 1000, 3),
            "p50_p95_p99_max": (
                np.percentile(x, [50, 95, 99, 100], method="inverted_cdf") / 1000
            )
            .round(3)
            .tolist(),
            "above_50ms": int((x > 50_000_000).sum()),
        }

    return {
        "repeat": timing(repeated.ravel()),
        "hold": timing(sparse.ravel()),
        "expiry": timing(adaptive.ravel()),
        "expiry_fresh": timing(adaptive[active]),
        "expiry_skipped": timing(adaptive[~active]),
        "head_fresh": timing(head[active]),
    }


def assess(obs, truth, names, cut, dev):
    result = {}
    for j, rate in enumerate(RATES):
        rows = obs[:, j]
        metrics = {}
        counts = {}
        for label, mask, mouse in choices(rows, cut):
            if not dev and label == "expiry":
                # The actual test proposals came from the JVM with frozen limits.
                if not np.array_equal(mask, rows["expiry"]) or not np.array_equal(
                    mouse, rows["proposal"]
                ):
                    raise ValueError("held JVM parity")
                mask = rows["expiry"]
                mouse = rows["proposal"]
            k = as_keys(mask)
            m = summarize(k, mouse, truth, names)
            if label == "expiry":
                m["removed_ticks"] = {
                    "forward": int(((rows["hold"] & ~mask & 1) != 0).sum()),
                    "jump": int(((rows["hold"] & ~mask & 16) != 0).sum()),
                    "yaw": int(
                        ((rows["sparse"][..., 1] != 0) & (mouse[..., 1] == 0)).sum()
                    ),
                }
            metrics[label] = m
            counts[label] = paired_counts(k, mouse, truth, names)
        block = {
            "visible_frames": int((rows["age"] == 0).sum()),
            "mean_observation_hz": round(float((rows["age"] == 0).mean() * 20), 6),
            "metrics": metrics,
            "inference_us": costs(rows, names),
        }
        if j > 0:
            block["episode_bootstrap_differences"] = {
                "guarded_minus_straight": compare(
                    counts["guarded"], counts["straight"]
                ),
                "guarded_minus_repeat": compare(counts["guarded"], counts["repeat"]),
                "expiry_minus_hold": compare(counts["expiry"], counts["hold"]),
                "expiry_minus_repeat": compare(counts["expiry"], counts["repeat"]),
            }
            guard, baseline = metrics["guarded"], metrics["repeat"]
            block["guarded_pass"] = bool(
                guard["triple"][0] > baseline["triple"][0]
                and guard["idle_rate"] <= baseline["idle_rate"]
                and guard["utility"] >= metrics["straight"]["utility"]
            )
        result[rate] = block
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("dev", "test"))
    p.add_argument("--cache", nargs="+", required=True, type=Path)
    p.add_argument(
        "--local", type=Path, help="Optional local c07/00478 MP4 for development"
    )
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    dev = a.part == "dev"
    output = a.output or (DEVELOPMENT if dev else FINAL)
    if output.exists():
        p.error("use a new output path")
    if dev:
        if not a.output and LOCK.exists():
            p.error("already frozen")
        cuts = [0.5, 0.5, 0.5]
    else:
        lock = json.loads(LOCK.read_bytes())
        if lock != fingerprint():
            p.error("source or protocol mismatch")
        cuts = lock["thresholds"]
    obs, y, names, audit = collect(a, dev, cuts)
    report = {
        "part": a.part,
        "timing_jar": TIMING,
        "head": digest(WEIGHTS),
        "episodes": audit,
        "windows": len(y),
        "ticks": len(y) * TICKS,
        "java_thresholds": cuts,
        "java": subprocess.check_output(
            ["java", "-version"], text=True, stderr=subprocess.STDOUT
        ).splitlines()[0],
        "ffmpeg": subprocess.check_output(
            ["ffmpeg", "-version"], text=True
        ).splitlines()[0],
    }
    if dev:
        grid = calibrate(obs, y, names)
        cuts = grid[0]["thresholds"]
        report["candidates"] = len(grid)
        report["winner_and_next_four"] = grid[:5]
    else:
        report["protocol_sha256"] = digest(LOCK)
    report["thresholds"] = cuts
    report["rates"] = assess(obs, y, names, cuts, dev)
    report["guarded_thresholds"] = GUARDED
    report["guarded_pass"] = all(report["rates"][r]["guarded_pass"] for r in RATES[1:])
    print("thresholds", cuts, "ticks per rate", report["ticks"])
    for label, rate in report["rates"].items():
        print(
            label,
            "utility",
            {name: r["utility"] for name, r in rate["metrics"].items()},
        )
    dump(output, report)
    if dev and not a.output:
        dump(LOCK, fingerprint())


if __name__ == "__main__":
    main()
