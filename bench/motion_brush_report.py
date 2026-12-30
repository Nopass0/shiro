"""Freeze and then assess bounded suppression on six new public VPT sessions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_brush as brush
from bench import motion_brush_jvm as jvm
from bench import motion_sprint_report as earlier
from bench.motion_impulse_cache import cache, space
from bench.personal_timing_report import dump
from scripts.vpt_stream import REV, SPLIT

TARGETS = (
    ("c07/12644", 189, 2581741056, 2582543360, 56281902),
    ("c09/05296", 104, 1633249792, 1634060288, 126304461),
    ("c07/02954", 52, 2142201856, 2142674432, 67581565),
    ("c09/00202", 4, 4113266688, 4114110976, 134819131),
    ("c07/02551", 44, 4529821184, 4530749952, 94711341),
    ("c09/00678", 15, 4564213760, 4564997120, 121011985),
)
SEED = 148394
DRAWS = 4096
MODES = ("cold", "lesson")


def prior():
    return earlier.prior() + json.loads(earlier.HELD.read_bytes())["rows"]


def targets():
    rows = [
        {
            "episode": episode,
            "group": episode[:3],
            "shard": shard,
            "offset": offset,
            "start": start,
            "bytes": n,
            "fold": "test",
        }
        for episode, shard, offset, start, n in TARGETS
    ]
    used = prior()
    if (
        len(rows) != 6
        or sum(r["bytes"] for r in rows) > 610_000_000
        or max(r["bytes"] for r in rows) > 136_000_000
    ):
        raise ValueError("Recording count or byte limit")
    for keys in [("episode",), ("group", "shard")]:
        old = {tuple(r[k] for k in keys) for r in used}
        new = {tuple(r[k] for k in keys) for r in rows}
        if len(rows) != len(new) or new & old:
            raise ValueError("Holdout overlap")
    return rows


def protocol():
    pilot = json.loads(brush.DEV.read_bytes())
    parity = json.loads(brush.PARITY.read_bytes())
    weights = cache.sha(brush.WEIGHTS.read_bytes())
    if (
        parity["weights"] != weights
        or pilot["weights"] != weights
        or tuple(pilot["episodes"]) != cache.DEV
        or tuple(pilot["training_episodes"]) != cache.TRAIN
        or parity["episode"] != jvm.DEV
        or parity["jar"] != jvm.KNOWN
        or any(
            t["gate_disagreements"] or t["max_drift_error_deg"] > 0.0002
            for t in parity["decisions"].values()
        )
    ):
        raise ValueError("Incomplete development results")
    paths = (
        *jvm.JAVA,
        Path("bench/motion_brush.py"),
        Path("bench/motion_brush_fit.py"),
        Path("bench/motion_brush_jvm.py"),
        Path("bench/motion_brush_report.py"),
        Path("bench/motion_drift.py"),
        Path("bench/motion_pulse_cache.py"),
        Path("scripts/motion_packed.py"),
    )
    return {
        "selected_by": "Publisher test assignment, archive headers and size. All six shards are disjoint from training, development, earlier evaluations and each other.",
        "targets": targets(),
        "revision": REV,
        "split_sha256": SPLIT,
        "sha256": {
            p.as_posix(): cache.sha(p.read_bytes().replace(b"\r\n", b"\n"))
            for p in paths
        },
        "jar": jvm.KNOWN,
        "weights": weights,
        "base_filter": cache.sha(brush.drift.WEIGHTS.read_bytes()),
        "schedule": cache.RATES,
        "step_ms": 50,
        "ticks": cache.TICKS,
        "scope": "Buffered RGB replay, not a live game. Score every complete 160-tick window. Separate replay of complete blocks with lesson 160, ignored gap 20 and query 160. Only the seven earlier key states reach the learner. Secondary lesson analysis reuses the same recordings. No tuning on these sessions.",
        "limits": {
            "single_deg": brush.STEP,
            "prefix_l1_deg": brush.NET,
            "trial_travel_deg": brush.TOTAL,
            "max_movie_bytes": 136_000_000,
            "max_transient_bytes": jvm.BOUND,
        },
        "definitions": "One tiny command has no key proposal and 0 < max(abs(pitch), abs(yaw)) < .75. Rest means no measured rotation or movement keys. Full rest also has attack/use absent. Fine means 0 < max(abs(human pitch), abs(human yaw)) < .75, irrespective of keys. Useful fine is a tiny proposal reducing the fine two-axis L1 error relative to zero. Gain is that reduction. Report before pitch clamp and game rounding.",
        "comparators": "Original Packed Drift. Unbounded sum-of-angles threshold .12. Fixed .0015 with both budgets. Limit only .0125 with both budgets. Brush .0125 with both budgets and causal risk below .045. Every method uses the unmodified original proposal mask.",
        "primary": "Cold 20 Hz. Remove at least 8% of tiny proposals during rest and 2% during full rest. Positive paired lower 95% endpoint for rest removal fraction minus useful fine removal fraction. Remove more rest degrees and fewer useful fine proposals than fixed .0015.",
        "all": "Both modes at 20, 10, 5 and mixed Hz. At least 20 useful fine cases per cell. Remove at most 10% of useful fine proposals and 1% of their benefit in degrees. Added L1 on all fine targets <= .0001 degrees/tick. No increase in total L1, class or key changes, stale input, or reactivation. Require all trials cancelled at 4 Hz. No release on any failure.",
        "bootstrap": {
            "unit": "whole episode",
            "draws": DRAWS,
            "seed": SEED,
            "limits": [0.025, 0.975],
        },
    }


def ratio(a, b):
    return a / np.maximum(1e-12, b)


def scores(base, delta):
    return {
        "rest_fraction": ratio(delta["rest"], base["rest_tiny"]),
        "full_rest_fraction": ratio(delta["full_rest"], base["full_rest_tiny"]),
        "rest_travel_fraction": ratio(delta["rest_deg"], base["rest_tiny_deg"]),
        "helpful_omitted_fraction": ratio(delta["helpful_fine"], base["helpful_fine"]),
        "gain_lost_fraction": ratio(
            delta["helpful_gain_deg"], base["helpful_gain_deg"]
        ),
        "fine_l1_per_tick_change": ratio(delta["fine_l1_change"], base["fine"]),
        "overall_l1_per_tick_change": ratio(delta["l1_change"], base["ticks"]),
    }


def evaluate(z, y):
    masks, worst = jvm.predict(z)
    rows = {}
    for i, rate in enumerate(cache.RATES):
        part = z[:, i]
        c = part["before"].astype("f")
        obs = {k: m[:, i] for k, m in masks.items()}
        rows[rate] = brush.stats(part, y, c, obs)
    fresh = z["age"] == 0
    return {
        "rates": rows,
        "max_model_error_deg": worst,
        "gate_disagreements": 0,
        "extra_us": jvm.cpu.latency(z["ns"][fresh].astype(int).tolist()),
    }


def collect_one(row, folder, cp, folds):
    meta, raw = cache.scan(row["group"], row["shard"], folds, row["offset"])
    if any(meta[k] != v for k, v in row.items()):
        raise ValueError("Different archive member")
    cold, lesson = jvm.observe(folder, cp, meta, raw)
    # All frames have now been processed; query labels never enter either run.
    y, audit = cache.actions(raw)
    if len(y) != meta["count"]:
        raise ValueError("Label count")
    meta["axis_agreement"] = audit
    complete = y[: len(cold) * cache.TICKS].reshape(len(cold), cache.TICKS, 11)
    paired = y[: len(lesson) * jvm.replay.PAIR].reshape(
        len(lesson), jvm.replay.PAIR, 11
    )
    return {
        "meta": meta,
        "cold": evaluate(cold, complete),
        "lesson": evaluate(lesson, paired[:, -cache.TICKS :]),
    }


def collect(work, jar):
    lock = json.loads(brush.FREEZE.read_bytes())
    if json.loads(json.dumps(protocol())) != lock:
        raise RuntimeError("Protocol, candidates or code changed since freeze")
    digest = cache.sha(brush.FREEZE.read_text("utf8").encode())
    folds = cache.split()
    results = []
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work) as tmp:
        folder = Path(tmp)
        cp = jvm.compile_at(folder, jar)
        for row in lock["targets"]:
            name = row["episode"]
            if (
                folds[name] != "test"
                or space(work) + row["bytes"] + 1_000_000 > jvm.BOUND
            ):
                raise RuntimeError("Unseen split or storage guard")
            print("Start", name, flush=True)
            path = work / (digest[:12] + "-" + name.replace("/", "-") + ".json")
            if not path.exists():
                record = collect_one(row, folder, cp, folds)
                if list(folder.rglob("*.mp4")) or list(folder.rglob("*.keys")):
                    raise RuntimeError("Recording retained")
                dump(path, {"protocol": digest, "summary": record})
            blob = json.loads(path.read_bytes())
            record = blob["summary"]
            if blob["protocol"] != digest or any(
                record["meta"][k] != v for k, v in row.items()
            ):
                raise ValueError("Wrong rehearsal")
            results.append(record)
            print("Complete and removed", name, record["meta"]["count"], flush=True)
    return results, digest


def merge(rows):
    def totals(data):
        return {
            k: (max if k.startswith("max_") else sum)(a[k] for a in data)
            for k in data[0]
        }

    base = totals([a["base"] for a in rows])
    results = {"base": base, "effects": {}, "ratios": {}}
    for k in brush.METHODS:
        delta = totals([a["effects"][k] for a in rows])
        results["effects"][k] = delta
        results["ratios"][k] = {
            n: round(float(v), 10) for n, v in scores(base, delta).items()
        }
    return results


def paired(rows):
    ix = np.random.default_rng(SEED).integers(0, len(rows), (DRAWS, len(rows)))

    def rate(metric, key):
        numerator = np.array([a["effects"]["brush"][metric] for a in rows])[ix].sum(1)
        denominator = np.array([a["base"][key] for a in rows])[ix].sum(1)
        if np.min(denominator) <= 0:
            raise ValueError("Missing denominator in episode resample")
        return numerator / denominator

    diff = rate("rest", "rest_tiny") - rate("helpful_fine", "helpful_fine")
    return np.quantile(diff, [0.025, 0.975]).round(8).tolist()


def criteria(summary):
    gates = {}
    for mode in MODES:
        for name, rec in summary[mode].items():
            base, d = rec["base"], rec["effects"]["brush"]
            if name == "4":
                gates[mode + "_4"] = bool(
                    base["ticks"] == base["stopped"] * cache.TICKS
                    and d["suppressed"] == 0
                )
                continue
            gates[mode + "_" + name] = bool(
                base["helpful_fine"] >= 20
                and d["helpful_fine"] <= 0.10 * base["helpful_fine"]
                and d["helpful_gain_deg"] <= 0.01 * base["helpful_gain_deg"]
                and d["fine_l1_change"] <= 0.0001 * base["fine"]
                and d["l1_change"] <= 0
                and d["max_prefix"] <= brush.NET
                and d["max_travel"] <= brush.TOTAL
                and d["max_omission"] <= brush.STEP
            )
    main = summary["cold"]["20"]
    base = main["base"]
    g = main["effects"]["brush"]
    fixed = main["effects"]["fixed"]
    gates["primary"] = bool(
        base["rest_tiny"] > 0
        and base["full_rest_tiny"] > 0
        and g["rest"] >= 0.08 * base["rest_tiny"]
        and g["full_rest"] >= 0.02 * base["full_rest_tiny"]
        and g["rest_deg"] > fixed["rest_deg"]
        and g["helpful_fine"] < fixed["helpful_fine"]
        and main["rest_minus_useful_95"][0] > 0
    )
    return gates


def report(results, digest):
    combined = {}
    traces = []
    for mode in MODES:
        items = [r[mode] for r in results]
        combined[mode] = {
            rate: merge([a["rates"][rate] for a in items]) for rate in cache.RATES
        }
    primary = [r["cold"]["rates"]["20"] for r in results]
    combined["cold"]["20"]["rest_minus_useful_95"] = paired(primary)
    for r, obs in zip(results, primary, strict=True):
        traces.append(
            {
                "episode": r["meta"]["episode"],
                "cold20": {
                    name: obs[name] if name == "base" else obs["effects"][name]
                    for name in ("base", "fixed", "brush")
                },
                "extra_us": {name: r[name]["extra_us"] for name in MODES},
            }
        )
    gates = criteria(combined)
    return {
        "freeze": digest,
        "rows": [r["meta"] for r in results],
        "traffic_video_bytes": sum(r["meta"]["bytes"] for r in results),
        "rates": combined,
        "recordings": traces,
        "max_model_error_deg": max(
            r[m]["max_model_error_deg"] for r in results for m in MODES
        ),
        "gate_disagreements": sum(
            r[m]["gate_disagreements"] for r in results for m in MODES
        ),
        "criteria": gates,
        "passed": all(gates.values()),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--work", type=Path)
    ap.add_argument("--jar", type=Path)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.freeze:
        dump(args.output or brush.FREEZE, protocol())
    else:
        if not args.work or not args.jar:
            ap.error("--work and --jar are required")
        symbols = report(*collect(args.work, args.jar))
        dump(args.output or brush.HELD, symbols)
        print(symbols["criteria"])
