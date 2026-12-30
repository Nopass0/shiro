"""Paired RGB feedback check of the distributable Java studio. No game or VPT required."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import struct
import subprocess
import tempfile
from pathlib import Path

from scripts.minecraft import compile_sources, java_cmd
from scripts.motion_anchor import BLOB, REPO, SRC
from scripts.motion_fresh import sha, write_zip

JAR = "Shiro-Anchor-Lab.jar"
PACKAGE = "dev.shiro.motion"
BASE = 6734200
MAPS = 84
WIN_MAPS = 28
RATES = ("20", "10", "5", "mixed", "4")
MODES = ("off", "search", "learned")
RUNS = tuple(f"{a}_{b}" for a in RATES for b in MODES) + (
    "sensitivity_low",
    "sensitivity_high",
    "occluded",
    "duplicate",
    "stop",
    "frozen",
    "blank",
)
N = 80
STATES = ("start", "following", "waiting", "lost", "stale", "manual", "end")
ROW = struct.Struct(">" + str(N + 11) + "i2f")
FILES = ("Anchor", "Studio", "Survey", "Lab")
PAIRS = REPO / "bench/AnchorPairs.java"
AUDIT = REPO / "bench/AnchorSurvey.java"
SCREEN = REPO / "bench/AnchorDemo.java"


def program(root):
    out = root / "runtime"
    out.mkdir()
    compile_sources([SRC / f"{s}.java" for s in FILES], out, [])
    data = {
        "shiro/anchor.bin": BLOB.read_bytes(),
        "META-INF/MANIFEST.MF": b"Manifest-Version: 1.0\r\nMain-Class: dev.shiro.motion.Lab\r\n\r\n",
    }
    for p in (out / "dev/shiro/motion").glob("*.class"):
        raw = p.read_bytes()
        if p.stem.split("$")[0] not in FILES or any(
            v in raw
            for v in [
                b"net/minecraft",
                b"net/fabricmc",
                b"java/net/",
                b"java/awt/Robot",
                b"ProcessBuilder",
            ]
        ):
            raise ValueError("Unexpected class in lab")
        data[p.relative_to(out).as_posix()] = raw
    target = root / JAR
    target.write_bytes(write_zip(data, jar=True))
    return target


def check_classes(jar, folder):
    out = folder / "tests"
    out.mkdir()
    compile_sources([AUDIT, SCREEN], out, [jar])
    return os.pathsep.join(map(str, (jar, out)))


def java(cp, cls, headless=True):
    j = java_cmd() + ["-Xverify:all", "-XX:-UseSuperWord", "-XX:UseAVX=0"]
    if headless:
        j.append("-Djava.awt.headless=true")
    return [*j, "-cp", cp, PACKAGE + "." + cls]


def percentile(times, p):
    if not times:
        return None
    return round(times[int((len(times) - 1) * p)] * 0.001, 3)


def stats(rows):
    n = len(rows)
    times = sorted(t for record in rows for t in record[:N] if t >= 0)
    (
        moves,
        commands,
        follow,
        misses,
        worse,
        covered,
        wide,
        _,
        unsafe,
        unsafe_turns,
        _,
    ) = (sum(rec[N + i] for rec in rows) for i in range(11))
    m = {s: sum(rec[N + 7] == i for rec in rows) for i, s in enumerate(STATES)}
    return {
        "maps": n,
        "ticks": n * N,
        "observations": moves,
        "turns": commands,
        "correct": follow,
        "wrong": misses,
        "turn_worse_by_point_two": worse,
        "centered": covered,
        "outside_eight": wide,
        "unsafe_lock": unsafe,
        "unsafe_turn": unsafe_turns,
        "states": m,
        "error_before_px": round(statistics.mean(rec[-2] for rec in rows), 5),
        "error_after_px": round(statistics.mean(rec[-1] for rec in rows), 5),
        "min_maps_centered": sum(rec[N + 5] >= 0.75 * N for rec in rows),
        "cost_us": {
            "p50": percentile(times, 0.5),
            "p95": percentile(times, 0.95),
            "p99": percentile(times, 0.99),
            "max": percentile(times, 1),
        },
    }


def unpack(raw, amount):
    if len(raw) != amount * len(RUNS) * ROW.size:
        raise RuntimeError("Incomplete studio replay")
    records = list(ROW.iter_unpack(raw))
    digest = hashlib.sha256()
    for r in records:
        digest.update(struct.pack(">11i", *r[N : N + 11]))
    results = {key: stats(records[i :: len(RUNS)]) for i, key in enumerate(RUNS)}
    improved = {}
    for label in RATES:
        off = records[RUNS.index(label + "_off") :: len(RUNS)]
        control = records[RUNS.index(label + "_learned") :: len(RUNS)]
        differences = [a[-2] - b[-2] for a, b in zip(off, control, strict=True)]
        improved[label] = {
            "better": sum(d > 0.01 for d in differences),
            "worse": sum(d < -0.01 for d in differences),
            "equal": sum(abs(d) <= 0.01 for d in differences),
            "avg_gain_px": round(statistics.mean(differences), 5),
        }
    return {
        "integer_states_sha256": digest.hexdigest(),
        "summary": results,
        "paired": improved,
    }


def criteria(payload):
    s = payload["summary"]
    n = s["20_learned"]["maps"]
    out = {}
    for hz in ("20", "10", "5", "mixed"):
        base, pred = (s[hz + "_" + name] for name in ("off", "learned"))
        out[hz + "_gain"] = pred["error_before_px"] < 0.70 * base["error_before_px"]
        out[hz + "_maps"] = payload["paired"][hz]["better"] >= 0.65 * n
        out[hz + "_precision"] = pred["wrong"] <= max(0.01 * pred["correct"], 1)
        out[hz + "_p95"] = pred["cost_us"]["p95"] <= 3500
    out["4_stops"] = s["4_learned"]["turns"] == 0
    out["guards"] = all(
        s[k]["unsafe_turn"] == 0 and s[k]["unsafe_lock"] == 0
        for k in ("occluded", "duplicate", "stop", "frozen", "blank")
    )
    return out


def replay(jar, cp, count, shift=True, seed=BASE):
    cmd = java(cp, "AnchorSurvey") + [str(seed), str(count), str(shift).lower()]
    raw = subprocess.check_output(cmd)
    info = unpack(raw, count)
    return dict(
        seed=seed,
        shift=shift,
        n=count,
        os=platform.system(),
        cpu=os.environ.get("SHIRO_ANCHOR_CPU", "unknown"),
        lab_sha256=sha(jar.read_bytes()),
        model=sha(BLOB.read_bytes()),
        parity_prefix=unpack(
            raw[: WIN_MAPS * len(RUNS) * ROW.size], min(WIN_MAPS, count)
        )["integer_states_sha256"],
        checks=criteria(info),
        **info,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--windows", action="store_true")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--window", action="store_true")
    ap.add_argument("--jar", type=Path)
    args = ap.parse_args()
    if args.dev and args.windows:
        ap.error("Select one sample")
    if args.output.exists() or args.jar and args.jar.exists():
        ap.error("Please choose new files")
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        j = program(root)
        cp = check_classes(j, root)
        count = 20 if args.dev else WIN_MAPS if args.windows else MAPS
        if args.window:
            subprocess.run(
                [*java(cp, "AnchorDemo", False), "windows"], timeout=60, check=True
            )
        data = replay(j, cp, count, not args.dev, 2150000 if args.dev else BASE)
        if args.jar:
            args.jar.write_bytes(j.read_bytes())
    args.output.write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print("lab", data["lab_sha256"], "integer parity", data["parity_prefix"])
    for rate, paired in data["paired"].items():
        print(rate, paired)
    if not all(data["checks"].values()):
        raise SystemExit("Check the studio report")


if __name__ == "__main__":
    main()
