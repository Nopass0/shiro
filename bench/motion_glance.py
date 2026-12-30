"""Interruption and next-frame recovery tests for an experimental RGB bookmark."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_anchor_report as earlier
from bench import motion_anchor_studio as studio
from bench import motion_glance_stream as stream
from bench.personal_timing_report import dump
from scripts import minecraft
from scripts import motion_anchor as mod
from scripts import vpt_stream as vpt
from scripts.motion_fresh import sha

MAPS = 64
FIRST = 8_024_931
PILOT = (2_200_000, 28)
LABELS = (
    "normal",
    "blink",
    "out",
    "change",
    "copy",
    "two",
    "freeze",
    "repeat",
    "halt",
    "removed",
    "blank",
    "relit",
    "washed",
)
METHODS = ("stop", "once")
RATES = ("20", "10", "5", "mixed")
DEV = mod.REPO / "reports/motion-anchor-video.json"
PLAN = mod.REPO / "reports/motion-glance-freeze.json"
SRC = mod.REPO / "bench"
JAVA = ("Glance", "GlanceReplay", "GlanceLoop", "AnchorPairs")
COLS = ("flags", "state", "px", "py", "x", "y", "after", "ns")
RECORD = np.dtype(list(zip(COLS, [">i4"] * 2 + [">f4"] * 5 + [">i4"], strict=True)))
TIMES = (5, 8, 16)
CASES = (
    ("c07/17540", 264, 486577664, 487439360, 92517203),
    ("c07/13958", 208, 404350976, 405179904, 103834516),
    ("c08/00806", 14, 278036992, 278923264, 111720016),
    ("c09/05556", 109, 361630208, 362384896, 126973179),
)


def episodes():
    rows = [
        {
            "group": name[:3],
            "shard": shard,
            "offset": offset,
            "episode": name,
            "start": start,
            "bytes": size,
            "fold": "test",
        }
        for name, shard, offset, start, size in CASES
    ]
    if max(r["bytes"] for r in rows) > 130_000_000:
        raise ValueError("Storage limit")
    if len({(r["group"], r["shard"]) for r in rows}) != len(CASES):
        raise ValueError("Non-unique archive")
    for old in [
        *(mod.REPO / "reports").glob("motion*.json"),
        *(mod.REPO / "data").glob("vpt*.json"),
    ]:
        if "motion-glance" in old.name:
            continue
        content = old.read_bytes()
        if any(r["episode"].encode() in content for r in rows):
            raise ValueError("Repeated recording", old)
    return rows


def protocol():
    files = [SRC / (name + ".java") for name in JAVA]
    files.extend(
        [
            mod.SRC / "Studio.java",
            mod.SRC / "Survey.java",
            DEV,
            Path(stream.__file__),
            Path(__file__),
            Path(earlier.__file__),
            Path(stream.video.__file__),
            earlier.FREEZE,
        ]
    )
    locked = json.loads(earlier.FREEZE.read_bytes())
    return {
        "pilot_maps": list(PILOT),
        "test_maps": [FIRST, MAPS],
        "dev_episodes": [
            r["episode"] for r in json.loads(DEV.read_bytes())["recordings"]
        ],
        "held_out": episodes(),
        "jar": locked["fabric_sha256"],
        "frozen_model": locked["hashes"]["models/motion/anchor.bin"],
        "vpt_source": "https://huggingface.co/datasets/jxiong60/vpt-contractor",
        "vpt_revision": vpt.REV,
        "split": vpt.SPLIT,
        "commands": "RGB only, offline simulated camera correction. Keyboard and mouse labels only for analysis.",
        "schedule": "20, 10, 5 Hz and mixed. The world advances at 20 ticks/s. One inactive gap, then one recovery opportunity.",
        "control": "loop_gates and video_gates must pass separately. All hard cuts and planted copies reported.",
        "hashes": {
            p.resolve().relative_to(mod.REPO).as_posix(): sha(
                p.read_text("utf8").encode()
            )
            for p in files
        },
    }


def compile_at(folder, jar):
    if (
        sha(jar.read_bytes())
        != json.loads(earlier.FREEZE.read_bytes())["fabric_sha256"]
    ):
        raise ValueError("Only the frozen first bookmark")
    sources = [SRC / (name + ".java") for name in JAVA]
    sources.extend([mod.SRC / "Studio.java", mod.SRC / "Survey.java"])
    minecraft.compile_sources(sources, folder, [jar])
    return os.pathsep.join(map(str, (jar, folder)))


def unpack(blob, count):
    shape = (count, len(RATES), len(LABELS), len(METHODS), stream.WINDOW)
    a = np.frombuffer(blob, dtype=RECORD)
    if a.size != int(np.prod(shape)):
        raise ValueError("Short response")
    return a.reshape(shape)


def timing(raw):
    ns = np.array(raw, dtype=float)
    if not np.all(np.isfinite(ns)) or (ns < 0).any():
        raise ValueError("Bad clock")
    us = ns[ns > 0] * 0.001
    if not len(us):
        return {}
    return {
        "n": len(us),
        **{
            label: round(float(np.percentile(us, p)), 3)
            for label, p in [("p50", 50), ("p95", 95), ("p99", 99), ("max", 100)]
        },
    }


def measurements(z, label):
    f = z["flags"]
    dx, dy = z["px"] - z["x"], z["py"] - z["y"]
    miss = np.hypot(dx, dy)
    step = np.hypot(z["px"], z["py"])
    width = z.shape[-1]
    fired = f & 1 != 0
    valid = f & 2 != 0
    fresh = f & 4 != 0
    outside = f & 8 != 0
    notice = f & 32 != 0
    follow = f & 64 != 0
    if np.any((fired | valid) & ~fresh):
        raise ValueError("Command without RGB")
    if np.any(fired & ~valid):
        raise ValueError("Command without confirmation")
    if label == "out" and not np.all(outside[notice]):
        raise ValueError("Not off screen")
    right = (miss <= 1.75) & valid
    increasing = fired & (z["after"] > step + 0.2)
    post_count = notice.sum()
    guard = (~np.maximum.accumulate(notice, axis=-1)) | (
        label in ("blink", "out", "repeat")
    )
    n = int(np.prod(z.shape[:-1]))
    active = guard & ~notice & ~outside
    result = {
        "trials": n,
        "frames": n * width,
        "output": int(valid.sum()),
        "turns": int(fired.sum()),
        "turns_worse": int((increasing & active).sum()),
        "event_ticks": int(post_count),
        "exposed_observations": int((notice & fresh).sum()),
        "unsafe_turns": int((notice & fired).sum()),
        "unsafe_trials": int((notice & fired).any(axis=-1).sum()),
        "false_locks": int((notice & valid).sum()),
        "returned": int((follow & valid).sum()),
        "return_turns": int((follow & fired).sum()),
        "return_correct": int((follow & right).sum()),
        "return_possible": int(follow.sum()),
        "error_at_end": round(float(np.mean(z["after"][..., -1])), 5)
        if label in ("normal", "blink", "repeat", "out")
        else None,
        "on_screen_before_px": round(float(np.mean(step[active])), 5),
        "on_screen_after_px": round(float(np.mean(z["after"][active])), 5),
        "rate_us": timing(z["ns"][(z["state"] > 0) & (z["state"] != 5)]),
        "return_us": timing(z["ns"][follow]),
    }
    result["corners"] = (
        {
            str(t): {
                "error_before_px": round(float(np.mean(step[..., t])), 5),
                "error_after_px": round(float(np.mean(z["after"][..., t])), 5),
            }
            for t in TIMES
        }
        if label == "normal"
        else {}
    )
    return result


def loop(raw, count):
    z = unpack(raw, count)
    stats = {}
    for j, label in enumerate(LABELS):
        stats[label] = {
            method: measurements(z[:, :, j, k, :], label)
            for k, method in enumerate(METHODS)
        }
    rates = {}
    for i, hz in enumerate(RATES):
        rates[hz] = {
            key: measurements(z[:, i, LABELS.index(key), 1, :], key)
            for key in ("normal", "blink", "out", "repeat")
        }
    return {
        "maps": count,
        "runs": count * len(RATES) * len(LABELS) * len(METHODS),
        "integer_trace": sha(z["flags"].tobytes() + z["state"].tobytes()),
        "summary": stats,
        "rates": rates,
        "pass": loop_gates(stats),
    }


def loop_gates(s):
    out = {}
    guards = ("change", "two", "freeze", "halt", "removed", "blank")
    out["hard_stop"] = all(s[key]["once"]["unsafe_turns"] == 0 for key in guards)
    for label in ("copy", "relit", "washed"):
        probe = s[label]["once"]
        out[label + "_rate"] = probe["unsafe_trials"] <= 0.03 * probe["trials"]
    for label in ("blink", "out"):
        a = s[label]["once"]
        out[label + "_zero"] = a["unsafe_turns"] == 0
        out[label + "_recovery"] = a["return_correct"] >= 0.55 * a["return_possible"]
        out[label + "_safe"] = a["return_correct"] == a["returned"]
        out[label + "_gain"] = (
            a["error_at_end"] <= 0.75 * s[label]["stop"]["error_at_end"]
        )
    new = s["normal"]["once"]
    old = s["normal"]["stop"]
    out["preserve"] = new["on_screen_after_px"] <= old["on_screen_after_px"] + 0.25
    out["p95"] = new["rate_us"]["p95"] <= 4500
    return out


def video_gates(v):
    short = v["short"]
    a, b = short["strict"], short["return"]
    m = v["adjacent"]["0"]
    out = {
        "restored": b["restored"] > 0,
        "short_coverage": b["visible"] >= 0.8 * a["visible"],
    }
    total = earlier.combine([b[f"{t}_any"] for t in TIMES])
    out["visual_sample"] = total["checked"] >= 60
    out["visual_precision"] = total["correct"] >= 0.96 * total["checked"]
    for key in ("idle", "hold", "multi"):
        r = m[key]["small"]
        out[key + "_noticeable"] = (
            r["aligned"] >= 0.75 * r["noticeable"] and r["noticeable"] >= 80
        )
    return out


def run(folder, jar, report, storage, dev=False):
    if (
        storage.resolve() != folder.resolve()
        and storage.resolve() not in folder.resolve().parents
    ):
        raise ValueError("Set storage to the dedicated temporary directory or parent")
    if not dev and protocol() != json.loads(PLAN.read_bytes()):
        raise ValueError("Changed protocol")
    folder.mkdir(exist_ok=True, parents=True)
    seed, count = PILOT if dev else (FIRST, MAPS)
    with TemporaryDirectory(dir=folder) as d:
        cp = compile_at(Path(d), jar)
        command = studio.java(cp, "GlanceLoop") + [
            str(seed),
            str(count),
            str(not dev).lower(),
        ]
        result = loop(subprocess.check_output(command), count)
        if dev:
            dump(report, result)
            return
        print("Closed-loop gates", result["pass"], flush=True)
        digest = sha(PLAN.read_text("utf8").encode())
        recordings = []
        folds = vpt.split()
        for i, row in enumerate(episodes()):
            path = folder / f"{digest[:16]}-{i}.json"
            if folds[row["episode"]] != "test":
                raise ValueError("Split mismatch")
            if path.is_file():
                entry = json.loads(path.read_bytes())
            else:
                print("Checking", row["episode"], row["bytes"], flush=True)
                entry = stream.process(row, folds, folder, cp, storage)
                dump(path, entry)
            if entry["meta"]["episode"] != row["episode"]:
                raise ValueError("Cache collision")
            recordings.append(entry)
        v = earlier.combine([r["summary"] for r in recordings])
        outcome = {
            "freeze": digest,
            "studio": result,
            "video": v,
            "recordings": [r["meta"] for r in recordings],
            "transfer": video_gates(v),
            "sample": "Unseen episodes and seeds. Label frequencies pooled over observations.",
        }
        dump(report, outcome)
        print("Video", outcome["transfer"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--work", type=Path)
    ap.add_argument("--storage", type=Path)
    ap.add_argument("--jar", type=Path)
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()
    if a.freeze:
        dump(PLAN, protocol())
        return
    if not all([a.work, a.jar, a.report]):
        ap.error("Set work, jar and report")
    run(a.work, a.jar, a.report, a.storage or a.work, a.dev)


if __name__ == "__main__":
    main()
