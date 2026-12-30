"""Freeze the paired studio and observational VPT checks, then replay one video at a time."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from bench import motion_anchor_studio as studio
from bench import motion_anchor_video as video
from bench.personal_timing_report import dump
from scripts import minecraft
from scripts import motion_anchor as mod
from scripts import vpt_stream as vpt
from scripts.motion_fresh import sha

TASKS = (
    ("c06/53954", 119, 117720576, 117898752, 23069668),
    ("c06/43252", 113, 125585920, 125729280, 23614931),
    ("c09/05344", 105, 918687744, 919518720, 86387733),
    ("c07/05189", 88, 0, 824320, 92130409),
)
DEV = "c06/19002"
ROOT = mod.REPO
FREEZE = ROOT / "reports/motion-anchor-freeze.json"
FIT = ROOT / "reports/motion-anchor-fit.json"
SCRIPT = Path(__file__).resolve()
BOUND = 250 * 2**20


def targets():
    rows = [
        {
            "episode": key,
            "group": key[:3],
            "shard": shard,
            "offset": offset,
            "start": start,
            "bytes": size,
            "fold": "test",
        }
        for key, shard, offset, start, size in TASKS
    ]
    if len({(r["group"], r["shard"]) for r in rows}) != 4:
        raise ValueError("Video source reuse")
    if (
        max(r["bytes"] for r in rows) > video.LIMIT
        or sum(r["bytes"] for r in rows) > 226_000_000
    ):
        raise ValueError("Byte budget")
    names = {r["episode"] for r in rows}
    if len(names) != 4 or DEV in names:
        raise ValueError("Name collision")
    previous = [
        *(ROOT / "data").glob("vpt*.json"),
        *(ROOT / "reports").glob("motion-*.json"),
    ]
    for path in previous:
        if path.name.startswith("motion-anchor"):
            continue
        blob = path.read_bytes()
        if any(n.encode() in blob for n in names):
            raise ValueError("Previously used", path)
    return rows


def plan():
    files = [
        SCRIPT,
        Path(video.__file__),
        Path(studio.__file__),
        Path(mod.__file__),
        mod.BASE,
        mod.BLOB,
        FIT,
        studio.PAIRS,
        studio.SCREEN,
        studio.AUDIT,
        *(mod.SRC / f"{k}.java" for k in (*studio.FILES, "Bookmark", "BookmarkMod")),
    ]
    hashes = {}
    for path in files:
        path = path.resolve()
        raw = path.read_bytes()
        hashes[path.relative_to(ROOT).as_posix()] = sha(
            raw if path == mod.BLOB else raw.replace(b"\r\n", b"\n")
        )
    if sha(mod.BLOB.read_bytes()) != json.loads(FIT.read_bytes())["train"]["sha256"]:
        raise ValueError("Changed model")
    return {
        "train": "Only the original generated scene, 880 maps",
        "fabric_sha256": "9b1600da9048d3ee207a88785adcffc54e9b89e5192553770120c0dab5fef0b6",
        "lab_sha256": "03e1e17ca25a98d3017145595f209bff31f3b66eb0acbe1414cffd9eb6a7154b",
        "dev": DEV,
        "studio": {
            "seed": studio.BASE,
            "maps": studio.MAPS,
            "shift": True,
            "first_windows": studio.WIN_MAPS,
            "criteria": "motion_anchor_studio.criteria on all maps, including stopped runs",
        },
        "vpt": {
            "revision": vpt.REV,
            "split_sha": vpt.SPLIT,
            "rows": targets(),
            "source": "https://huggingface.co/datasets/jxiong60/vpt-contractor",
            "allocation": "Unseen episodes in the official test split. Shards also contain earlier test videos. No identities claimed.",
            "warning": "Warp labels are exact simulated offsets. Natural motion uses only a filtered high-resolution proxy and separate human annotations. No live game control.",
            "plan": "All complete 2 s starts for stateful coverage. Every 10 frames for paired predictions. Lags 1,4,8 ticks. Acceptance fixed at 0.94.",
            "criteria": "video_checks after all four files. Report fails openly. Only the synthetic lab ever moves a camera.",
        },
        "hashes": hashes,
    }


def combine(rows):
    if not rows:
        raise ValueError("Empty comparison")
    if isinstance(rows[0], dict):
        keys = rows[0].keys()
        if not all(row.keys() == keys for row in rows):
            raise ValueError("Mismatched metrics")
        return {name: combine([r[name] for r in rows]) for name in keys}
    return sum(rows)


def video_checks(totals):
    pos = combine(
        [totals["results"]["warp_" + k] for k in ("precision", "small", "sweep")]
    )
    neg = combine(
        [totals["results"]["warp_" + k] for k in ("cover", "duplicate", "switch")]
    )
    small = totals["results"]["warp_precision"]["learned"]
    live = totals["results"]["live"]
    pred = live["learned"]
    human = combine([v["small"] for v in totals["human"].values()])
    return {
        "warp_coverage": pos["learned"]["scored"] >= 0.50 * pos["labelled"],
        "warp_precision": pos["learned"]["right"]
        >= 0.99 * pos["learned"]["scored"]
        > 0,
        "warp_skipped": neg["learned"]["false_alarm"] <= 0.03 * neg["labelled"],
        "warp_duplicate": totals["results"]["warp_duplicate"]["learned"]["false_alarm"]
        == 0,
        "subpixel_mae": small["distance"] <= 0.20 * small["scored"]
        and small["scored"] >= 40,
        "flow_sample": live["labelled"] >= 100,
        "flow_coverage": pred["scored"] >= 0.5 * live["labelled"],
        "flow_precision": pred["right"] >= 0.95 * pred["scored"] > 0,
        "human_small": human["accepted"] >= 30
        and human["consistent"] >= 0.8 * human["accepted"],
        "stop": totals["sequence"]["retained_after_stop"] == 0,
    }


def report(results, digest):
    total = {
        "results": combine([r["results"] for r in results]),
        "human": combine([r["human"]["groups"] for r in results]),
        "sequence": combine([r["sequence"] for r in results]),
    }
    return {
        "freeze": digest,
        "recordings": [r["recording"] for r in results],
        "control": video_checks(total),
        "summary": total,
        "individual": results,
    }


def used(path):
    return sum(
        p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink()
    )


def collect(work, jar, storage):
    if (
        work.resolve() != storage.resolve()
        and storage.resolve() not in work.resolve().parents
    ):
        raise ValueError("Set storage to the temporary-data parent")
    if json.loads(FREEZE.read_bytes()) != plan():
        raise ValueError("Freeze mismatch")
    digest = sha(FREEZE.read_text("utf8").encode())
    from zipfile import ZipFile

    with ZipFile(jar) as z:
        if (
            z.read("shiro/anchor.bin") != mod.BLOB.read_bytes()
            or sha(jar.read_bytes())
            != "9b1600da9048d3ee207a88785adcffc54e9b89e5192553770120c0dab5fef0b6"
        ):
            raise ValueError("Wrong JAR")
    folds = vpt.split()
    result = []
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work) as t:
        folder = Path(t)
        minecraft.compile_sources(
            [studio.PAIRS, mod.SRC / "Studio.java"], folder, [jar]
        )
        java = studio.java(os.pathsep.join(map(str, (jar, folder))), "AnchorPairs") + [
            "pairs"
        ]
        for order, row in enumerate(targets()):
            if folds[row["episode"]] != "test":
                raise ValueError("Unexpected fold")
            path = work / f"{digest[:12]}-{order}.json"
            if path.exists():
                entry = json.loads(path.read_bytes())
                if entry["recording"]["episode"] != row["episode"]:
                    raise ValueError("Wrong cache")
            else:
                if used(storage) + row["bytes"] + 2**20 > BOUND:
                    raise RuntimeError("Storage cap")
                print("Processing", row["episode"], row["bytes"], flush=True)
                entry = video.one(row, folds, folder, java)
                dump(path, entry)
            result.append(entry)
    return report(result, digest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--work", type=Path)
    ap.add_argument("--storage", type=Path)
    ap.add_argument("--jar", type=Path)
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()
    if a.freeze:
        dump(FREEZE, plan())
        return
    if not all((a.work, a.jar, a.report)):
        ap.error("Set work, jar and report")
    outcome = collect(a.work, a.jar, a.storage or a.work)
    dump(a.report, outcome)
    print(outcome["control"], flush=True)


if __name__ == "__main__":
    main()
