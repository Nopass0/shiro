"""Seal and compare sparse gate guidance across the independent OpenGL courses."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_course as env
from bench import motion_still_course as guard
from bench import motion_stride_fit as fit

DEV = Path("reports/motion-stride-dev.json")
LOCK = Path("reports/motion-stride-freeze.json")
REPORT = Path("reports/motion-stride-held.json")
RUNNER = Path("bench/StrideRun.java")
SELF = Path("bench/motion_stride.py")
PREVIEW = (26000, 24)
MAPS = {"ordinary": (80321, 48), "perspective": (97001, 48)}
N_BOOT = 4096
BOOT_SEED = 352973
SKINS = ("clear", "together")
ARMS = ("pace", "stride")
MINIMUM = {"20": 0.95, "10": 0.85, "5": 1.80, "mixed": 0.85, "drop": 0.85}
ID = ("overlay", "stream", "seed", "start", "policy")


def expected(first, n):
    for overlay in SKINS:
        for stream in env.RATES + env.FAULTS:
            # The animated scene is intentionally not blank when the source is blank.
            if stream == "blank" and overlay == "together":
                continue
            for seed in range(first, first + n):
                for start in (1,) if stream in env.FAULTS else (0, 1):
                    for policy in ARMS:
                        yield overlay, stream, seed, start, policy


def read(folder, first, n):
    keys = set(expected(first, n))
    with (folder / "runs.csv").open(encoding="ascii") as stream:
        records = []
        for items in csv.DictReader(stream):
            row = {
                k: v
                if k in ("overlay", "stream", "policy")
                else float(v)
                if k == "progress"
                else int(v)
                for k, v in items.items()
            }
            group = tuple(row[k] for k in ID)
            if group not in keys:
                raise ValueError("unexpected trial", group)
            keys.remove(group)
            env.check({**row, "policy": "timing"})
            if (
                not 0
                <= row["held_motion"]
                <= row["hud_changed"]
                <= row["held"]
                <= row["ticks"]
                or row["actions"] > row["ticks"]
            ):
                raise ValueError("invalid action counts")
            records.append(row)
    if keys:
        raise ValueError("missing trials")
    return sorted(records, key=lambda x: tuple(x[k] for k in ID))


def estimate(records, mode):
    changes = []
    for runs in env.group(records, ["seed"]).values():
        by_arm = env.group(runs, ["policy"])
        if len(runs) != 4 or any(
            {r["start"] for r in by_arm[a,]} != {0, 1} for a in ARMS
        ):
            raise ValueError("pair")

        def value(policy, by_arm=by_arm):
            return (
                sum(
                    row["gates"] if mode == "5" else int(row["finish"] > 0)
                    for row in by_arm[policy,]
                )
                / 2
            )

        changes.append(value("stride") - value("pace"))
    arr = np.array(changes)
    ix = np.random.default_rng(BOOT_SEED).integers(len(arr), size=(N_BOOT, len(arr)))
    return {
        "mean": round(float(arr.mean()), 6),
        "interval": np.percentile(arr[ix].mean(1), [2.5, 97.5]).round(6).tolist(),
    }


def pause(records, stream):
    end = env.EVENT + (3 if stream == "frozen" else 0)
    return {
        "trials": len(records),
        "started": sum(0 < r["before"] and r["stop"] >= env.EVENT for r in records),
        "timely": sum(r["stop"] == end for r in records),
        "after": sum(r["after"] for r in records),
        "held_motion": sum(r["held_motion"] for r in records),
    }


def comparisons(records, folder):
    checks = {}
    rollouts = {}
    for (mode,), rows in env.group(records, ["stream"]).items():
        by = env.group(rows, ["policy"])
        arms = {}
        if mode in env.FAULTS:
            for (name,), runs in by.items():
                info = pause(runs, mode)
                arms[name] = info
                checks[f"{name}_stop_{mode}"] = (
                    info["timely"] == info["started"] == info["trials"]
                    and not info["after"]
                    and not info["held_motion"]
                )
            rollouts[mode] = arms
            continue
        for (name,), runs in by.items():
            result = env.stats(runs)
            result["held"] = sum(r["held"] for r in runs)
            result["held_motion"] = sum(r["held_motion"] for r in runs)
            for roll in [0, 1]:
                result["rolling" if roll else "stationary"] = env.stats(
                    [r for r in runs if r["start"] == roll]
                )
            result["latency"] = env.durations(
                folder, runs, runs[0]["overlay"] + "-" + name, mode
            )
            arms[name] = result
            checks[f"{name}_stale_{mode}"] = (
                result["held_motion"] == result["equal_actions"] == 0
            )
        delta = estimate(rows, mode)
        arms["effect"] = delta
        now = arms["stride"]
        metric = "gates" if mode == "5" else "finishes"
        checks[mode + "_minimum"] = now[metric] >= MINIMUM[mode] * now["trials"]
        if mode == "20":

            def body(record):
                return {k: v for k, v in record.items() if k != "policy"}

            checks["preserve_20"] = all(
                body(a) == body(b)
                for a, b in zip(by["pace",], by["stride",], strict=True)
            )
        elif mode == "5":
            checks["low_noninferior"] = delta["mean"] >= -0.02
        else:
            checks[mode + "_gain"] = delta["interval"][0] > 0
        rollouts[mode] = arms
    return {"checks": checks, "pass": all(checks.values()), "results": rollouts}


def evaluate(folder, first, n):
    rows = read(folder, first, n)
    groups = env.group(rows, ["overlay"])
    trials = {k: comparisons(groups[k,], folder) for k in SKINS}
    return {
        "csv": env.sha(folder / "runs.csv"),
        "rows": len(rows),
        "first": first,
        "count": n,
        **trials,
    }


def spec():
    if guard.lock() != json.loads(guard.LOCK.read_bytes()):
        raise ValueError("earlier lock")
    cfg = json.loads(fit.REPORT.read_bytes())
    if not all(guard.sha(Path(k)) == v for k, v in cfg["inputs"].items()):
        raise ValueError("source mismatch")
    if cfg["phases"][-1]["sha256"] != env.sha(fit.WEIGHTS):
        raise ValueError("weights")
    if json.loads(DEV.read_bytes())["first"] != PREVIEW[0]:
        raise ValueError("development map issue")
    return {
        "files": {
            str(p): guard.sha(p)
            for p in [
                RUNNER,
                SELF,
                fit.REPORT,
                guard.LOCK,
                DEV,
                Path("scripts/motion_fresh.py"),
            ]
        },
        "jar": env.JAR,
        "stride": env.sha(fit.WEIGHTS),
        "fleck": env.sha(guard.fleck.WEIGHTS),
        "trained": [16000, 16639],
        "pilot": [26000, 26023],
        "new_maps": {k: [first, first + n - 1] for k, (first, n) in MAPS.items()},
        "scheduled": sum(len(list(expected(a, b))) for a, b in MAPS.values()),
        "arms": list(ARMS),
        "skins": list(SKINS),
        "minimum": MINIMUM,
        "criteria": "Each terrain and overlay group independently. At 20 frames/s preserve every outcome. At 10, mixed and drop require a positive paired lower endpoint for finishes. At 5 use gates per attempt with no more than 0.02 fewer than pace. At all rates require the stated minima and no actions on stale or skipped input by either actor. On safety probes require every trial to have input before tick 57, release then, and remain off. Require cancellation on the same tick, fourth repeat at 60 for frozen images. Blank probe only without overlay. Both starts for performance, rolling only for interruptions.",
        "physics": "20 steps/s simulation, input requested per step, no more than one movement per fresh observation. Commands run through trial guards. No game or physical input devices.",
        "interval": "Paired by layout, both start states together, percentile 95%, no multiplicity adjustment",
        "resamples": N_BOOT,
        "seed": BOOT_SEED,
    }


def compile_at(root, sdk):
    cp = env.compile_course(root, sdk, False, [*guard.CODE, fit.CODE, RUNNER])
    target = root / "classes/shiro"
    target.mkdir(exist_ok=True)
    (target / "fleck.bin").write_bytes(guard.fleck.WEIGHTS.read_bytes())
    return cp


def run(folder, sdk, dev):
    if not dev and spec() != json.loads(LOCK.read_bytes()):
        raise ValueError("protocol mismatch")
    folder.mkdir(parents=True)
    sets = {"development": PREVIEW} if dev else MAPS
    summary = {}
    with TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        cp = compile_at(stage, sdk)
        for group, (first, n) in sets.items():
            where = folder / group
            where.mkdir()
            env.invoke(
                stage,
                cp,
                "StrideRun",
                guard.WEIGHTS.resolve(),
                fit.WEIGHTS.resolve(),
                where.resolve(),
                first,
                n,
                egl=True,
            )
            entry = evaluate(where, first, n)
            summary[group] = entry
            print(
                group,
                "rows",
                entry["rows"],
                "pass",
                [entry[a]["pass"] for a in SKINS],
                flush=True,
            )
    if dev:
        env.write(folder / "report.json", summary["development"])
    else:
        env.write(folder / "report.json", {"lock": guard.sha(LOCK), **summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["dev", "freeze", "held"])
    parser.add_argument("--work", type=Path)
    parser.add_argument("--sdk", type=Path)
    args = parser.parse_args()
    if args.mode == "freeze":
        env.write(LOCK, spec())
    elif args.work is not None and args.sdk is not None:
        run(args.work, args.sdk, args.mode == "dev")
    else:
        parser.error("need --work and --sdk")
