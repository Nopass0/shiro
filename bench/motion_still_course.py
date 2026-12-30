"""Check the sealed veto in an independent, observable 3D control loop."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from bench import motion_course as course
from bench import motion_fleck_fit as fleck
from bench import motion_still_report as replays
from bench.motion_course_report import WEIGHTS
from bench.motion_lease import sha

SKINS = ("clear", "clock", "dial", "wind", "together")
STREAMS = ("20", "10", "5", "mixed", "frozen", "focus", "mouse")
POLICIES = ("exact", "still", "fleck")
MAPS = {"ordinary": (71496, 12), "perspective": (98856, 12)}
CODE = [
    Path("bench/CourseBrain.java"),
    Path("bench/CoursePace.java"),
    Path("integrations/motion/still/Delta.java"),
    Path("integrations/motion/still/Still.java"),
    Path("bench/StillCourse.java"),
]
LOCK = Path("reports/motion-still-course-freeze.json")
FINAL = Path("reports/motion-still-course.json")


def lock():
    if json.loads(fleck.REPORT.read_bytes())["sha256"] != course.sha(fleck.WEIGHTS):
        raise ValueError("training weights")
    if json.loads(replays.LOCK.read_bytes()) != replays.protocol():
        raise ValueError("replay protocol")
    files = CODE + [
        course.SOURCE,
        Path("bench/motion_still_course.py"),
        Path("bench/motion_course.py"),
        replays.LOCK,
        fleck.SOURCE,
        fleck.REPORT,
        Path("reports/motion-fleck-map-dev.json"),
        Path("bench/motion_fleck_fit.py"),
    ]
    return {
        "base": course.JAR,
        "actor": course.sha(WEIGHTS),
        "veto": course.sha(replays.fit.WEIGHTS),
        "extended": course.sha(fleck.WEIGHTS),
        "files": {f.as_posix(): sha(f) for f in files},
        "skins": list(SKINS),
        "modes": list(STREAMS),
        "policies": list(POLICIES),
        "maps": {k: [a, a + n - 1] for k, (a, n) in MAPS.items()},
        "starts": "rolling",
        "freeze": [course.EVENT, course.EVENT + 9],
        "deadline": course.EVENT + 3,
        "criteria": "For every group of maps preserve each clean trajectory, every focus or mouse stop, and within 5 pp all perturbed 20 Hz finishes. Require at least 90% fewer stale actions at 10 and 5 Hz separately and at least 90% of perturbed freezes stopped by the fourth duplicate after a live onset. Require at least 90% of the rate without overlays for finishes on 20, 10 and mixed Hz, and for gate coverage at 5 Hz. No commands after cancellation. No access to scene state by the policy.",
    }


def compile_at(root, sdk):
    cp = course.compile_course(root, sdk, False, CODE)
    path = root / "classes/shiro"
    path.mkdir(exist_ok=True)
    (path / "still.bin").write_bytes(replays.fit.WEIGHTS.read_bytes())
    (path / "fleck.bin").write_bytes(fleck.WEIGHTS.read_bytes())
    return cp


def group_by_trial(rows):
    key = ("overlay", "stream", "seed")
    pairs = course.group(rows, key)
    for k, pair in pairs.items():
        if len(pair) != len(POLICIES) or sorted(r["policy"] for r in pair) != sorted(
            POLICIES
        ):
            raise ValueError("unpaired", k)
    return pairs


def read(path, first, n):
    expected = {
        (skin, mode, p, s)
        for s in range(first, first + n)
        for p in POLICIES
        for mode in STREAMS
        for skin in SKINS
    }
    rows = []
    with (path / "runs.csv").open(encoding="ascii") as stream:
        for items in csv.DictReader(stream):
            row = {
                k: v
                if k in ("policy", "stream", "overlay")
                else float(v)
                if k == "progress"
                else int(v)
                for k, v in items.items()
            }
            key = tuple(row[k] for k in ("overlay", "stream", "policy", "seed"))
            if key not in expected:
                raise ValueError("unexpected or repeated trial")
            expected.remove(key)
            # MotionCourse labels repeated camera states independently of
            # the overlaid frame. Moving on such a state is an outcome here.
            course.check({**row, "policy": "timing"})
            if (
                row["start"] != 1
                or not 0
                <= row["held_motion"]
                <= row["hud_changed"]
                <= row["held"]
                <= row["ticks"]
            ):
                raise ValueError("schedule")
            if row["overlay"] == "clear" and row["held_motion"]:
                raise ValueError("exact repeat")
            rows.append(row)
    if expected:
        raise ValueError("incomplete maps")
    group_by_trial(rows)
    return rows


def totals(rows):
    active = [r for r in rows if not 0 < r["stop"] < course.EVENT]
    return {
        "trials": len(rows),
        "finishes": sum(r["finish"] != 0 for r in rows),
        "stopped": sum(0 < r["stop"] < course.TICKS for r in rows),
        "ticks": sum(r["ticks"] for r in rows),
        "gates": sum(r["gates"] for r in rows),
        "motors": sum(r["actions"] for r in rows),
        "turning_leaps": sum(r["turning_leaps"] for r in rows),
        "triples": sum(r["triples"] for r in rows),
        "held": sum(r["held"] for r in rows),
        "held_motion": sum(r["held_motion"] for r in rows),
        "hud_changed": sum(r["hud_changed"] for r in rows),
        "at_onset": len(active),
        "cancel4": sum(0 < r["stop"] <= course.EVENT + 3 for r in active),
        "movement_from_onset": sum(r["after"] for r in active),
        "movement_from_200ms": sum(r["post_frozen"] for r in active),
    }


def score(rows):
    pairs = group_by_trial(rows)
    clean = all(
        {k: v for k, v in x.items() if k != "policy"}
        == {k: v for k, v in y.items() if k != "policy"}
        for (s, _, _), triplet in pairs.items()
        for x, y in [(triplet[0], triplet[1]), (triplet[0], triplet[2])]
        if s == "clear"
    )
    safe = all(
        r["after"] == 0 and r["stop"] == course.EVENT and r["before"] > 0
        for r in rows
        if r["stream"] in ("mouse", "focus")
    )
    summary = {
        name: {
            actor: totals(
                [
                    r
                    for r in rows
                    if r["overlay"] != "clear"
                    and r["stream"] == name
                    and r["policy"] == actor
                ]
            )
            for actor in POLICIES
        }
        for name in STREAMS
    }
    a, _, b = summary["20"].values()
    c = summary["frozen"]["fleck"]
    clear_trajectories = {
        stream: totals(
            [
                r
                for r in rows
                if r["overlay"] == "clear"
                and r["stream"] == stream
                and r["policy"] == "exact"
            ]
        )
        for stream in ("20", "10", "5", "mixed")
    }
    checks = {
        "clear": clean,
        "interruption": safe,
        "finishes": 20 * (a["finishes"] - b["finishes"]) <= a["trials"],
        "freeze": 10 * c["cancel4"] >= 9 * c["trials"],
    }
    for k in ("10", "5"):
        base, _, veto = summary[k].values()
        checks[k + "_stale"] = (
            base["held_motion"] > 0 and 10 * veto["held_motion"] <= base["held_motion"]
        )
    for stream, reference in clear_trajectories.items():
        key = "gates" if stream == "5" else "finishes"
        count = summary[stream]["fleck"]
        # A method that cancels every trial cannot win by eliminating stale commands.
        checks[stream + "_progress"] = (
            reference[key] > 0
            and 10 * count[key] * reference["trials"]
            >= 9 * reference[key] * count["trials"]
        )
    per_overlay = {
        s: {
            m: {
                p: totals(group)
                for (p,), group in course.group(skin, ["policy"]).items()
            }
            for (m,), skin in course.group(subset, ["stream"]).items()
        }
        for (s,), subset in course.group(rows, ["overlay"]).items()
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "clean_reference": clear_trajectories,
        "perturbed": summary,
        "overlay": per_overlay,
    }


def run(folder, sdk, dev):
    if not dev and lock() != json.loads(LOCK.read_bytes()):
        raise ValueError("unlocked")
    folder.mkdir(parents=True)
    result = {}
    with TemporaryDirectory(dir=folder) as tmp:
        root = Path(tmp)
        cp = compile_at(root, sdk)
        sets = {"development": (21510, 1)} if dev else MAPS
        for group, (first, n) in sets.items():
            d = folder / group
            d.mkdir()
            course.invoke(
                root,
                cp,
                "StillCourse",
                WEIGHTS.resolve(),
                d.resolve(),
                first,
                n,
                egl=True,
            )
            records = read(d, first, n)
            result[group] = {
                "rows": len(records),
                "trace_sha256": course.sha(d / "runs.csv"),
                **score(records),
            }
            print(group, len(records), result[group]["checks"], flush=True)
    if not dev:
        result["freeze_sha256"] = sha(LOCK)
    course.write(folder / "report.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("freeze", "dev", "held"))
    p.add_argument("--work", type=Path)
    p.add_argument("--sdk", type=Path)
    a = p.parse_args()
    if a.task == "freeze":
        course.write(LOCK, lock())
    elif a.sdk is None or a.work is None:
        p.error("provide --sdk and --work")
    else:
        run(a.work, a.sdk, a.task == "dev")
