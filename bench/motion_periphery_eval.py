"""Reproducible, same-frame comparison of optical readout and next-action prediction."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import cv2
import numpy as np

from bench import motion_periphery as eye
from bench import motion_periphery_choose as choose
from bench import motion_periphery_fit as fit
from bench.personal_timing_report import dump
from scripts.motion_fresh import sha

ROOT = eye.ROOT.parent
TRAINING = ROOT / "reports"
RESULT = TRAINING / "motion-periphery-hold.json"
FROZEN = TRAINING / "motion-periphery-freeze.json"
CONTROL = eye.ROOT / "PeripheryCompare.java"
PRIOR = "15d4f58c45cb3de743bc952369fe4c528a144a4b396f840cbd70f7631f1a2e81"
CASES = (
    ("c07/00575", 11, 520739840, 521590784, 131774037),
    ("c09/06484", 128, 697040896, 697922048, 131542212),
    ("c07/06026", 102, 815937024, 816764416, 117124182),
    ("c08/03316", 46, 588013568, 588850688, 107266015),
    ("c08/02001", 30, 933064192, 933890560, 101721086),
    ("c06/15595", 40, 680291840, 680976384, 104856879),
)
REPLAY = np.dtype(
    [
        ("anchor", eye.glance.stream.STATE),
        ("state", ">i4"),
        ("keys", ">i4"),
        ("yaw", ">f4"),
        ("pitch", ">f4"),
        ("ns", ">i4"),
    ]
)
STUDIES = ("readout", "forecast")


def files(name):
    return (
        TRAINING / f"motion-periphery-{name}.json",
        ROOT / f"models/motion/periphery-{name}.bin",
    )


def verify(name):
    path, model = files(name)
    record = json.loads(path.read_bytes())
    v = record["selected"]["model"]
    best = record["dev_candidates"][v]
    blob = model.read_bytes()
    if record["offset"] != STUDIES.index(name) or best["fit"]["sha256"] != sha(blob):
        raise ValueError("Mismatched model", name)
    return record["selected"], blob, best["thresholds"]


def protocol():
    prev = set()
    for file in [*TRAINING.glob("motion*.json"), *(ROOT / "data").glob("vpt*.json")]:
        if file in (FROZEN, RESULT):
            continue
        source = file.read_bytes()
        for key, *_ in CASES:
            if key.encode() in source:
                raise ValueError("Repeated holdout", key, file)
    for k in STUDIES:
        verify(k)
        rows = json.loads(files(k)[0].read_bytes())
        fitrows = rows["train"] + rows["dev"]
        if any(r["fold"] != "train" for r in fitrows):
            raise ValueError("Invalid split")
        prev.update((r["group"], r["shard"]) for r in fitrows)
    seen = {(name[:3], shard) for name, shard, *_ in CASES}
    if len(seen) != len(CASES) or seen & prev:
        raise ValueError("Repeated archive")
    hashes = {}
    for f in [
        Path(__file__).resolve(),
        fit.READER,
        choose.SELECTOR,
        CONTROL,
        eye.glance.PLAN,
        *files("readout"),
        *files("forecast"),
    ]:
        hashes[f.relative_to(ROOT).as_posix()] = sha(f.read_bytes())
    return {
        "protocol": "Same observations, zero-label inference. Peripheral flow uses adjacent images. Forecast compares label i+1 against images at most i+1. No commands sent.",
        "video": list(map(list, CASES)),
        "reader": eye.signature(),
        "code": hashes,
        "prior": PRIOR,
        "gates": "gates() freezes readout, uncalibrated 0.18 deg direction and action criteria separately.",
    }


def observations(movie, row, cp):
    timings = []
    chunks = []
    features = []
    v = eye.video
    cmd = eye.glance.studio.java(cp, "PeripheryCompare")
    last = None
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        try:
            for frame in v.frames(row, movie):
                rgb = v.small(frame)
                p.stdin.write(rgb.tobytes())
                p.stdin.flush()
                start = perf_counter_ns()
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                if last is not None:
                    points = eye.alignment(last, gray)
                    timings.append(perf_counter_ns() - start)
                    features.append(points.astype("f2"))
                    pair = p.stdout.read(REPLAY.itemsize)
                    if len(pair) != REPLAY.itemsize:
                        raise EOFError("Short telemetry")
                    chunks.append(pair)
                last = gray
        finally:
            p.stdin.close()
            if p.wait() != 0:
                raise RuntimeError("JVM replay")
    flow = np.array(features, dtype="f")
    z = np.frombuffer(b"".join(chunks), dtype=REPLAY)
    if len(z) + 1 != row["count"] or not np.isfinite(flow).all():
        raise ValueError("Video mismatch")
    return flow, z, np.array(timings)


def confmat(gold, pred):
    positives = int(gold.sum())
    tp = int((gold & pred).sum())
    count = int(pred.sum())
    return {
        "actual": positives,
        "proposed": count,
        "correct": tp,
        "precision": round(tp / max(1, count), 6),
        "recall": round(tp / max(1, positives), 6),
        "f1": round(2 * tp / max(1, count + positives), 6),
    }


def buttons(pred):
    # Opposing directions and sprint while crouching are withheld.
    p = pred.copy()
    for i, j in [(0, 1), (2, 3), (5, 6)]:
        mix = p[:, i] & p[:, j]
        p[mix, i] = p[mix, j] = False
    return p


def action_scores(data, angle, go, pred):
    key = data["label"][:, 3:]
    ok = data["slots"]
    actual = key[ok]
    action = pred[ok]
    active = actual.any(1)
    correct = np.all(actual == action, axis=1)
    many = actual.sum(1) >= 2
    name = {
        k: confmat(actual[:, i], action[:, i]) for i, k in enumerate(fit.CLASSES[3:])
    }
    target = data["target"][ok]
    headed = (angle[ok] * target).sum(1) > 0
    moving = fit.norm(target) >= 0.15
    follow = go[ok] & headed
    hold = data["hold"][ok]
    compound = many & moving
    jump = actual[:, 4] & moving & (actual[:, :4].any(1))
    return {
        "keys": name,
        "n": len(action),
        "any": confmat(active, action.any(1)),
        "micro": confmat(actual, action),
        "exact": int(correct.sum()),
        "active_exact": int((correct & active).sum()),
        "held_exact": int((correct & hold).sum()),
        "held_n": int(hold.sum()),
        "multi_exact": int((correct & many).sum()),
        "multi_n": int(many.sum()),
        "multi_and_turn_exact": int((compound & correct & follow).sum()),
        "multi_and_turn_n": int(compound.sum()),
        "jump_walk_turn_exact": int((jump & correct & follow).sum()),
        "jump_walk_turn_n": int(jump.sum()),
        "idle_commands": int((~active & action.any(1)).sum()),
        "full_rest": int((~active & (fit.norm(target) == 0)).sum()),
        "rest_keys_or_turn": int(
            (~active & (fit.norm(target) == 0) & (go[ok] | action.any(1))).sum()
        ),
    }


def evaluate(base, labels, offset, model, source):
    policy, weights, thresholds = model
    x = choose.config(policy["model"], base, boundaries(len(labels) - 1))
    original = fit.annotation(labels)
    d = choose.forecast(original, [len(labels) - 1]) if offset else original
    data = {**x, **d}
    a, p = fit.apply(weights, x["x"], hidden=choose.width(policy["model"]))
    turn, go = choose.choose(data, (a, p), policy)
    # No extrapolation on frozen, featureless or stale captures. The original
    # detector remains in force in both directions, including repeat suppression.
    # The optical method abstains on a new trial’s first frame. The comparison
    # Controller gets its own initial prediction, even with no prior frame.
    available = (source["state"] == 1) & ((np.arange(len(source)) + 1) % 160 != 0)
    go &= available
    new = fit.score(data, turn, go)
    threshold = [thresholds[c] for c in fit.CLASSES[3:]]
    key = buttons((p[:, 3:] >= threshold) & (data["good"] & available)[:, None])
    baselines = fit.basic(data)
    old = source["keys"]
    old_angle = -np.column_stack([source["yaw"], source["pitch"]])
    old_go = fit.norm(old_angle) > 1e-5
    old_key = (old[:, None] & (1 << np.arange(7))) != 0
    score = {
        "trial": new,
        "keys": action_scores(data, turn, go, key),
        "old": baselines["old"],
        "vote": baselines["vote"],
        "project": baselines["project"],
    }
    if offset:
        score["previous"] = fit.score(data, old_angle, old_go)
        score["previous_keys"] = action_scores(data, old_angle, old_go, old_key)
        score["original_gain_deg_sum"] = round(
            float(
                (fit.norm(data["target"]) - fit.norm(old_angle - data["target"]))[
                    data["slots"]
                ].sum()
            ),
            6,
        )
    return score


def boundaries(n):
    # The first row is pair (0,1). Ignore pairs crossing the reset and
    # clear their motion descriptors so no old data can affect future steps.
    seq = np.arange(n)
    starts = np.flatnonzero((seq + 1) % 160 == 0)
    return np.diff(np.r_[0, starts, n])


def detail(data, old, labels, names):
    modes = {k: verify(k) for k in names}
    # For the paired command comparison the history is cleared every 160
    # ticks in both systems, including the original controller. Recompute
    # optical descriptors blockwise so that frame 160 starts a new context.
    data = data.copy()
    data[159::160] = 0
    spans = boundaries(len(data))
    chunks = [fit.areas(piece) for piece in np.split(data, np.cumsum(spans)[:-1])]
    x, rotated, raw, good = [np.concatenate(v) for v in zip(*chunks, strict=True)]
    center = old["anchor"]
    features = {
        "x": x,
        "point": rotated,
        "raw": raw,
        "good": good,
        "prior": np.column_stack((center["x"], center["y"])),
        "seen": center["state"] == 1,
    }
    return {
        k: evaluate(features, labels, STUDIES.index(k), modes[k], old) for k in modes
    }


def gates(total):
    checks = {}
    for k, z in total.items():
        t = z["trial"]
        out = {}
        for tag in choose.INDICATORS:
            r = t[tag]["small"]
            out[tag + "_precision"] = (
                r["said"] >= 80 and r["aligned"] >= 0.75 * r["said"]
            )
        out["more_correct"] = (
            t["any"]["small"]["aligned"] >= z["old"]["any"]["small"]["aligned"]
        )
        out["rest"] = t["any"]["still"]["said"] <= z["old"]["any"]["still"]["said"]
        out["gain"] = t["any"]["all"]["gain_deg_sum"] > max(
            0, z["vote"]["any"]["all"]["gain_deg_sum"]
        )
        if k == "forecast":
            out["keys_exact"] = (
                z["keys"]["active_exact"] > z["previous_keys"]["active_exact"]
            )
            out["multi_turn"] = (
                z["keys"]["multi_and_turn_exact"]
                >= z["previous_keys"]["multi_and_turn_exact"]
            )
            out["false_keys"] = (
                z["keys"]["idle_commands"] <= z["previous_keys"]["idle_commands"]
            )
        checks[k] = out
    return checks


def merge(rows):
    if isinstance(rows[0], dict):
        z = {name: merge([r[name] for r in rows]) for name in rows[0]}
        if {"precision", "recall", "f1"} <= z.keys():
            t = z["correct"]
            pred = z["proposed"]
            actual = z["actual"]
            z.update(
                precision=round(t / max(1, pred), 6),
                recall=round(t / max(1, actual), 6),
                f1=round(2 * t / max(1, pred + actual), 6),
            )
        return z
    return round(sum(rows), 6)


def compile_at(folder, jar, old):
    if sha(old.read_bytes()) != PRIOR:
        raise ValueError("Expected the frozen v3.1 base")
    cp = eye.glance.compile_at(folder, jar)
    eye.glance.minecraft.compile_sources([CONTROL], folder, [old, jar, folder])
    return os.pathsep.join((cp, str(old)))


def process(row, cp, folder, storage, folds):
    name, shard, offset, start, size = row
    if eye.used(storage) + size + 2**20 > eye.BOUND:
        raise ValueError("Storage")
    m, y = eye.manifest(folds, (name[:3], shard, offset))
    if (
        m["episode"] != name
        or m["fold"] != "test"
        or m["start"] != start
        or m["bytes"] != size
    ):
        raise ValueError("Unexpected source")
    with TemporaryDirectory(dir=folder) as sub:
        movie = Path(sub) / "single.mp4"
        m["sha256"] = eye.vpt.video(m, movie)
        pairs, old, timing = observations(movie, m, cp)
        movie.unlink()
    z = detail(pairs, old, y, STUDIES)
    return {
        "meta": m,
        "results": z,
        "times": {
            "grid_us": eye.glance.timing(timing),
            "anchor_us": eye.glance.timing(old["anchor"]["ns"]),
            "controller_us": eye.glance.timing(old["ns"][old["state"] == 1]),
        },
    }


def run(args):
    if args.freeze:
        dump(FROZEN, protocol())
        return
    if protocol() != json.loads(FROZEN.read_bytes()):
        raise ValueError("Changed inputs")
    folder = args.work
    storage = args.storage or folder
    if (
        storage.resolve() != folder.resolve()
        and storage.resolve() not in folder.resolve().parents
    ):
        raise ValueError("Isolate scratch path")
    folder.mkdir(exist_ok=True, parents=True)
    held = []
    folds = eye.vpt.split()
    digest = sha(FROZEN.read_bytes())
    with TemporaryDirectory(dir=folder) as d:
        cp = compile_at(Path(d), args.jar, args.prior)
        for i, case in enumerate(CASES):
            path = folder / f"{digest[:16]}-{i}.json"
            if not path.exists():
                print("Measure", case[0], case[-1], flush=True)
                result = process(case, cp, folder, storage, folds)
                dump(path, result)
            held.append(json.loads(path.read_bytes()))
    totals = merge([r["results"] for r in held])
    passed = gates(totals)
    summary = {"freeze": digest, "totals": totals, "gates": passed, "recordings": held}
    dump(args.report, summary)
    print(passed, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--work", type=Path)
    p.add_argument("--storage", type=Path)
    p.add_argument("--jar", type=Path)
    p.add_argument("--prior", type=Path)
    p.add_argument("--report", type=Path, default=RESULT)
    a = p.parse_args()
    if not a.freeze and not all((a.work, a.jar, a.prior)):
        p.error("--work, --jar and --prior are required")
    run(a)


if __name__ == "__main__":
    main()
