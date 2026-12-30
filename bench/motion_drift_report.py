"""Pre-register a paired out-of-world test before opening any new movie.

Only the support pass can read the seven movement keys from an earlier,
disjoint interval. The ordinary pass terminates first. No player or world
identifiers, labels, poses or query actions are input to either policy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_drift as drift
from bench import motion_drift_dev as dev
from bench import motion_drift_jvm as jvm
from bench import motion_takeoff_report as earlier
from bench.motion_impulse_cache import cache, space
from bench.motion_lease import timings
from bench.personal_timing_report import dump
from scripts.vpt_stream import REV, SPLIT, actions, scan, split

# Selected from publisher fold and archive headers. Each shard is disjoint
# from train, every development pool and every earlier held study.
TARGETS = (
    ("c09/05557", 109, 489718272, 490473472, 119001734),
    ("c07/15679", 234, 1338588160, 1339426304, 121213049),
    ("c07/00354", 6, 1388669440, 1389518336, 106971209),
    ("c09/02203", 47, 789650944, 790400512, 105280287),
    ("c09/01942", 44, 193281024, 193954816, 100149113),
    ("c07/00574", 11, 419149312, 419979776, 100403505),
    ("c07/05144", 87, 1255182336, 1255814656, 82036103),
    ("c09/08652", 154, 1242649600, 1243326464, 57058962),
    ("c07/13593", 203, 925520384, 926089728, 53003595),
    ("c09/01705", 41, 893519360, 893854720, 46137828),
)
SEED = 624793
DRAWS = 4096
BOUND = 180 * 1024**2
RATES = cache.RATES[:4]
T = drift.TICKS
PAIR = jvm.PAIR


def prior():
    return earlier.prior() + json.loads(earlier.REPORT.read_bytes())["rows"]


def targets():
    rows = [
        {
            "episode": e,
            "group": e[:3],
            "shard": s,
            "offset": a,
            "start": p,
            "bytes": b,
            "fold": "test",
        }
        for e, s, a, p, b in TARGETS
    ]
    old = prior()
    for fields in (("episode",), ("group", "shard")):
        used = {tuple(r[k] for k in fields) for r in old}
        fresh = {tuple(r[k] for k in fields) for r in rows}
        if used & fresh or len(fresh) != len(rows):
            raise ValueError("Reused holdout", fields)
    seen = {r["episode"] for r in old}
    if (
        len(rows) != 10
        or max(r["bytes"] for r in rows) > 125_000_000
        or not set(cache.TRAIN + cache.DEV + dev.MORE).issubset(seen)
    ):
        raise ValueError("Unknown comparison cohort")
    return rows


def code_hash(path):
    return cache.sha(path.read_bytes().replace(b"\r\n", b"\n"))


def protocol():
    pilot = json.loads(drift.DEV.read_bytes())
    calibration = json.loads(dev.REPORT.read_bytes())
    parity = json.loads(jvm.WORK.read_bytes())
    if (
        parity["weights"] != cache.sha(drift.WEIGHTS.read_bytes())
        or parity["weights"] != pilot["weights"]
        or parity["weights"] != calibration["weights"]
        or parity["direction_mismatches"]
        or parity["buttons_changed_by_corrector"]
        or parity["max_abs_degrees"] >= 0.001
        or parity["episode"] not in cache.DEV
        or tuple(calibration["additional_traces"]) != dev.MORE
    ):
        raise ValueError("Unverified model")
    files = [
        Path("bench/motion_drift" + suffix + ".py")
        for suffix in ("", "_fit", "_dev", "_jvm", "_report")
    ]
    files.extend(
        [
            *jvm.JAVA,
            jvm.WORK,
            drift.DEV,
            dev.REPORT,
            earlier.LOCK,
            earlier.REPORT,
            jvm.release.SOURCE.relative_to(Path.cwd()),
            jvm.release.fresh.SOURCE.relative_to(Path.cwd()),
            *map(
                Path,
                (
                    "scripts/motion_drift.py",
                    "scripts/motion_fresh.py",
                    "scripts/motion_pulse.py",
                    "scripts/vpt_stream.py",
                    "bench/motion_pulse_cache.py",
                    "bench/motion_impulse_fit.py",
                    "bench/motion_takeoff_report.py",
                    "bench/motion_lease.py",
                ),
            ),
        ]
    )
    return {
        "files": {str(p): code_hash(p) for p in files},
        "revision": REV,
        "split": SPLIT,
        "weights": parity["weights"],
        "jar": parity["jar"],
        "fresh_jar": jvm.release.previous.FRESH,
        "timing_jar": cache.TIMING,
        "train": list(cache.TRAIN),
        "development": list(cache.DEV + dev.MORE),
        "targets": targets(),
        "max_local_bytes": BOUND,
        "schedules": {
            "20": [1],
            "10": [2],
            "5": [4],
            "mixed": list(cache.PATTERN),
            "4": [5],
        },
        "trial": "All complete 160-tick windows. Java Trial guard with support available. Direction boundaries at ±0.75 degrees inclusive, before player pitch clamp. Score stopped, cold and duplicate ticks as neutral output. Drift is absolute signed angular error integrated over non-overlapping 10, 40 and 160 tick spans, without wrapping.",
        "primary": "At 20 Hz require positive lower endpoints for total exact agreement (seven keys and both axis classes) and reduction of summed angular MAE versus Fresh, no loss of exact agreement on active controls, pitch F1 loss <=0.003, no increased idle activation. Require lower summed path errors over 10 and 160 ticks.",
        "transfer": "Separately at 10, 5 and mixed require lower summed angular MAE and 10-tick error, no higher idle activation, exact agreement loss <=0.001, active exact loss <=0.002 and pitch F1 loss <=0.005. Include the slower comparator and paired intervals. Report 40-tick and active-only limitations.",
        "deployment": "All primary and transfer conditions including unchanged seven buttons and yaw class, no increased absolute motion on any tick, immediate release on duplicates and no resumption after 4 Hz stops. Require lower 10-tick and 160-tick error than simple slowdown at every rate, lower summed MAE than Fresh and no extra idle activation in the paired lesson probe. Research JAR stays separate, no automatic switching.",
        "lesson": "Second JVM only. Within each episode repeat disjoint blocks of 160 support RGB and seven keys, 20 ignored ticks, 160 query RGB. Compare the same query with and without a freshly reset one-use Timing lesson. Reuse the same lesson only across independent counterfactual replays. No access to support mouse, attack/use, query labels or poses. Lesson query ticks are a separate analysis, not extra samples.",
        "inference": "A causal input is computed only on accepted new RGB. 4 Hz is cancellation only. These are open-loop recorded trajectories. No game launched and no claim of closed-loop improvement.",
        "resampling": {
            "draws": DRAWS,
            "seed": SEED,
            "unit": "episode",
            "coverage": 0.95,
            "method": "paired percentile, same episode draws for all comparisons, no correction for multiple tests",
        },
    }


def bind(work, root, cp, folds, row, lock):
    target = work / (lock[:12] + "-" + row["episode"].replace("/", "-") + ".npz")
    if not target.exists():
        meta, raw = scan(row["group"], row["shard"], folds, row["offset"])
        if (
            any(meta.get(k) != v for k, v in row.items())
            or not PAIR <= meta["count"] <= 20000
        ):
            raise ValueError("Unpinned record or missing support")
        if space(work) + row["bytes"] + 12_000_000 > BOUND:
            raise ValueError("Storage cap")
        first, second = jvm.observe(root, cp, meta, raw)
        with TemporaryDirectory(dir=work) as folder:
            temp = Path(folder) / target.name
            np.savez_compressed(
                temp,
                first=first,
                second=second,
                meta=json.dumps(meta),
                raw=np.frombuffer(raw, "u1"),
                digest=cache.sha(first.tobytes() + second.tobytes()),
                lock=lock,
            )
            temp.rename(target)
    with np.load(target, allow_pickle=False) as f:
        first, second = f["first"], f["second"]
        raw = f["raw"].tobytes()
        meta = json.loads(str(f["meta"]))
        if (
            str(f["lock"]) != lock
            or any(row[k] != meta[k] for k in row)
            or cache.sha(raw) != meta["actions_sha256"]
            or cache.sha(first.tobytes() + second.tobytes()) != str(f["digest"])
            or first.shape != (meta["count"] // T, 5, T)
            or second.shape != (meta["count"] // PAIR, 5, 2, T)
        ):
            raise ValueError("Mismatched cached trace")
    jvm.check(first)
    for j in range(2):
        jvm.check(second[:, :, j])
    if not np.array_equal(second[:, :, 0]["age"], second[:, :, 1]["age"]):
        raise ValueError("Matched-query replay failed")
    return first, second, raw, meta


def collect(work, sdk):
    if protocol() != json.loads(drift.FREEZE.read_bytes()):
        raise ValueError("Frozen protocol mismatch")
    work.mkdir(exist_ok=True, parents=True)
    lock = code_hash(drift.FREEZE)
    folds = split()
    with TemporaryDirectory(dir=work) as d:
        root = Path(d)
        digest, cp = jvm.compile_at(root, sdk)
        if digest != protocol()["jar"]:
            raise ValueError("Rebuilt JAR changed")
        runs = []
        for row in targets():
            runs.append(bind(work, root, cp, folds, row, lock))
            print("Replayed", row["episode"], len(runs), space(work), flush=True)
    return runs


def layout(runs):
    rows = []
    tapes = []
    queries = []
    digests = {
        row[k] for row in prior() for k in ("actions_sha256", "sha256") if k in row
    }
    for z, q, raw, meta in runs:
        y, alignment = actions(raw)
        if len(y) != meta["count"]:
            raise ValueError("Frame alignment")
        for tag in ("actions_sha256", "sha256"):
            if meta[tag] in digests:
                raise ValueError("Duplicate material")
            digests.add(meta[tag])
        rows.append({**meta, "axis_agreement": alignment})
        tapes.append((z, y[: len(z) * T].reshape(-1, T, 11)))
        queries.append((q, y[: len(q) * PAIR].reshape(-1, PAIR, 11)[:, -T:]))

    def merge(items):
        z = np.concatenate([s[0] for s in items], dtype=jvm.RECORD)
        y = np.concatenate([s[1] for s in items])
        ids = np.repeat(np.arange(len(items)), [len(s[0]) for s in items])
        return z, y, ids

    return rows, merge(tapes), merge(queries)


def extra(s):
    return {
        "exact": s["exact"],
        "active_exact": s["active_exact"],
        "idle_false": s["idle_false"],
        "pitch_f1": s["pitch_f1"],
        "both_f1": s["both_f1"],
        "buttons_exact": s["buttons_exact"],
        "forward_turn_f1": s["forward_turn_f1"],
        "triple_f1": s["triple_f1"],
        "mae": s["mae_pitch"] + s["mae_yaw"],
        **{
            f"path_{h}": s[f"drift_{h}_pitch"] + s[f"drift_{h}_yaw"]
            for h in (10, 40, 160)
        },
    }


def comparison(a, b, ids):
    """Paired changes: new minus reference. Lower is better for errors."""
    n = int(ids.max()) + 1
    draw = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))

    def scores(c):
        pooled = np.stack([c[ids == j].sum(0) for j in range(n)])
        return extra(drift.scores(pooled[draw].sum(1))), extra(
            drift.scores(pooled.sum(0))
        )

    boot, x = scores(a)
    ref, y = scores(b)
    return {
        name: [
            round(float(x[name] - y[name]), 7),
            *np.quantile(boot[name] - ref[name], [0.025, 0.975]).round(7).tolist(),
        ]
        for name in x
    }


def counters(z, y, focus=None):
    source = z["camera"].astype("f")
    methods = (source, drift.slower(source, z["age"]), z["drift"].astype("f"))
    return {
        m: drift.counts(y, z["guard"], c, focus)
        for m, c in zip(drift.METHODS, methods, strict=True)
    }


def evaluate(run):
    z, y, ids = run
    results = {}
    for i, rate in enumerate(RATES):
        sample = z[:, i]
        now = sample["age"] == 0
        counts = counters(sample, y)
        fresh = counters(sample, y, now)
        latency = sample["ns"][now]
        results[rate] = {
            "ticks": sample.size,
            "updated": int(now.sum()),
            "stopped_windows": int((sample["age"][:, -1] < 0).sum()),
            "totals": {m: drift.summary(data) for m, data in counts.items()},
            "new_images_only": {m: drift.summary(data) for m, data in fresh.items()},
            "paired": {
                m: comparison(counts["drift"], counts[m], ids)
                for m in ("fresh", "slower")
            },
            "latency_on_new_images": {
                m: timings(latency[:, j]) for j, m in enumerate(("fresh", "drift"))
            },
        }
    return {
        "windows": len(z),
        "ticks": int(y[..., 0].size),
        "rates": results,
        "cancelled_at_4hz": int((z[:, 4, 4]["age"] < 0).sum()),
    }


def paired_query(run):
    z, y, ids = run
    out = {}
    for i, rate in enumerate(RATES):
        groups = [counters(z[:, i, j], y) for j in range(2)]
        out[rate] = {
            "changed_keys": int(
                np.count_nonzero(z[:, i, 0]["guard"] != z[:, i, 1]["guard"])
            ),
            "totals": {
                name + "_" + m: drift.summary(data[m])
                for name, data in zip(("cold", "adapted"), groups, strict=True)
                for m in ("fresh", "drift")
            },
            "lesson_effect": comparison(groups[1]["drift"], groups[0]["drift"], ids),
            "camera_after_lesson": comparison(
                groups[1]["drift"], groups[1]["fresh"], ids
            ),
        }
    return {"queries": len(z), "ticks": len(z) * T, "rates": out}


def criteria(main, lessons):
    high = main["rates"]["20"]["paired"]["fresh"]
    checks = {
        "20": bool(
            high["exact"][1] > 0
            and high["mae"][2] < 0
            and high["active_exact"][0] >= 0
            and high["pitch_f1"][0] >= -0.003
            and high["idle_false"][0] <= 0
            and high["path_10"][0] < 0
            and high["path_160"][0] < 0
        )
    }
    for rate in RATES[1:]:
        d = main["rates"][rate]["paired"]["fresh"]
        checks[rate] = bool(
            d["mae"][0] < 0
            and d["path_10"][0] < 0
            and d["idle_false"][0] <= 0
            and d["exact"][0] >= -0.001
            and d["active_exact"][0] >= -0.002
            and d["pitch_f1"][0] >= -0.005
        )
    for rate in RATES:
        slow = main["rates"][rate]["paired"]["slower"]
        taught = lessons["rates"][rate]["camera_after_lesson"]
        checks["slow_" + rate] = bool(
            slow["path_10"][0] < 0 and slow["path_160"][0] < 0
        )
        checks["lesson_" + rate] = bool(
            taught["mae"][0] < 0 and taught["idle_false"][0] <= 0
        )
    checks["4"] = main["cancelled_at_4hz"] == main["windows"]
    return checks


def evaluate_all(runs):
    rows, main, queries = layout(runs)
    result = evaluate(main)
    lessons = paired_query(queries)
    checks = criteria(result, lessons)
    return {
        "freeze": code_hash(drift.FREEZE),
        "rows": rows,
        "source_ticks": sum(r["count"] for r in rows),
        "label_alignment": "Pose audit only. Score camera against recorded mouse deltas at the same tick.",
        "primary": result,
        "support": lessons,
        "criteria": checks,
        "passed": all(checks.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--work", type=Path)
    p.add_argument("--sdk", type=Path)
    p.add_argument("--output", type=Path, default=drift.HELD)
    args = p.parse_args()
    if args.freeze:
        dump(drift.FREEZE, protocol())
    else:
        if not args.work or not args.sdk or args.output.exists():
            p.error("Use a fresh output, --work and --sdk")
        report = evaluate_all(collect(args.work, args.sdk))
        dump(args.output, report)
        print(report["criteria"])
