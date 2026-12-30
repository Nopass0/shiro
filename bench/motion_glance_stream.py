"""Small adjacent-turn diagnostic. Public games streamed individually, no footage exported."""

from __future__ import annotations

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from bench import motion_anchor_studio as studio
from bench import motion_anchor_video as video
from bench.motion_anchor_report import BOUND, used
from scripts import vpt_stream as vpt

LAGS = tuple(range(-3, 4))
TIMES = (5, 8, 16)
PERIOD = 20
WINDOW = 17
SIZE = 20
STATE = np.dtype(
    [("x", ">f4"), ("y", ">f4"), ("p", ">f4"), ("state", ">i4"), ("ns", ">i4")]
)
SCHEDULE = ("strict", "return")
PIXEL = 0.10
MOUSE = 0.15


def record(process):
    z = process.stdout.read(SIZE)
    if len(z) != SIZE:
        raise RuntimeError("Short Java output")
    return z


def load(raw):
    q = np.frombuffer(b"".join(raw), dtype=STATE)
    if not np.isfinite(np.stack([q["x"], q["y"], q["p"]])).all():
        raise ValueError("Invalid telemetry")
    return q


def replay(movie, row, cp):
    pairs = []
    track = []
    truths = []
    command = studio.java(cp, "GlanceReplay")
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        try:
            for tick, frame in enumerate(video.frames(row, movie)):
                step = tick % PERIOD
                p.stdin.write(video.small(frame).tobytes())
                p.stdin.flush()
                if tick > 0:
                    pairs.append(record(p))
                if step < WINDOW:
                    track.extend([record(p), record(p)])
                    if step == 0:
                        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                    elif step in TIMES:
                        label = video.track_reference(
                            gray, cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                        )
                        truths.append(label if label is not None else (np.nan, np.nan))
        finally:
            p.stdin.close()
            if p.wait() != 0:
                raise RuntimeError("Java replay failed")
    count = row["count"] // PERIOD
    anchor = load(track)[: count * WINDOW * 2].reshape(count, WINDOW, 2)
    point = np.array(truths)[: count * len(TIMES)].reshape(count, len(TIMES), 2)
    return load(pairs), anchor, point


def metrics(series, match, gold=None):
    dx = np.hypot(series["x"], series["y"])
    present = np.isin(series["state"], [1, 4])
    q = present & match
    out = {
        "total": int(match.sum()),
        "ok": int(q.sum()),
        "return": int((match & (series["state"] == 4)).sum()),
    }
    if gold is not None:
        known = np.isfinite(gold[:, 0]) & match
        good = known & q
        err = np.hypot(series["x"] - gold[:, 0], series["y"] - gold[:, 1])
        out.update(
            labelled=int(known.sum()),
            checked=int(good.sum()),
            correct=int((good & (err <= 1.75)).sum()),
            error_sum_px=round(float(err[good].sum()), 5),
            no_lock_cost_px=round(float(np.hypot(*gold[good].T).sum()), 5),
        )
    if np.any((dx > 0) & ~present):
        raise ValueError("Stale hint")
    return out


def masks(y, start, stop):
    # Lag diagnostic excludes endpoints. "Hold" requires that at least one of
    # seven motion keys is held throughout the slice plus the adjacent frames.
    interval = y[start[:, None] + np.arange(stop), :9].astype(bool)
    outer = y[np.maximum(0, start[:, None] + np.arange(-1, stop + 1)), :7].astype(bool)
    keys = interval[:, :, :7].any(1)
    return {
        "any": np.ones(len(start), bool),
        "idle": ~interval.any((1, 2)),
        "key": keys.any(1),
        "hold": outer.all(1).any(1),
        "multi": (interval[:, :, :7].sum(2) >= 2).any(1),
    }


def angles(y, ids, lag, amount):
    return -y[ids[:, None] + np.arange(amount) + lag, -2:].sum(axis=1)[:, ::-1]


def phase(y, pairs):
    ids = np.arange(6, len(pairs) - 6)
    if len(ids) < 100:
        raise ValueError("Need a longer clip")
    q = pairs[ids]
    answer = np.stack((q["x"], q["y"]), axis=1)
    seen = q["state"] == 1
    pixels = np.hypot(*answer.T)
    r = {}
    for lag in LAGS:
        truth = angles(y, ids, lag, 1)
        size = np.hypot(*truth.T)
        dot = (answer * truth).sum(1)
        r[str(lag)] = {}
        for name, bucket in masks(y, ids, 1).items():
            cols = {}
            for label, low, high in [("small", MOUSE, 2.0), ("normal", 2.0, 12.0)]:
                window = bucket & (size >= low) & (size < high)
                valid = window & seen
                visible = valid & (pixels >= PIXEL)
                direction = dot > 0
                cols[label] = {
                    "total": int(window.sum()),
                    "accepted": int(valid.sum()),
                    "right": int((valid & direction).sum()),
                    "noticeable": int(visible.sum()),
                    "aligned": int((visible & direction).sum()),
                }
            r[str(lag)][name] = cols
    return r


def summarize(y, pairs, anchor, labels):
    if len(pairs) != len(y) - 1:
        raise ValueError("Length mismatch")
    n = len(anchor)
    ids = np.arange(n) * PERIOD
    methods = {}
    for j, item in enumerate(SCHEDULE):
        steps = anchor[:, :, j]
        valid = np.isin(steps["state"], [1, 4])
        stopped = np.maximum.accumulate(np.isin(steps["state"], [3, 5]), axis=1)
        if np.any(stopped & valid):
            raise ValueError("Reacquisition after stop")
        if np.any((steps["state"] == 4)[:, 1:] & (steps[:, :-1]["state"] != 2)):
            raise ValueError("Non-adjacent recovery")
        counts = {
            "segments": n,
            "frames": int(valid.size),
            "visible": int(valid.sum()),
            "restored": int((steps["state"] == 4).sum()),
        }
        for e, step in enumerate(TIMES):
            data = steps[:, step]
            truth = labels[:, e]
            estimate = np.stack((data["x"], data["y"]), axis=1)
            m = angles(y, ids, 0, step)
            light = steps["state"][:, step]
            angle = np.linalg.norm(m, axis=1)
            for k, group in masks(y, ids, step).items():
                if k == "hold":
                    group[0] = False
                state = metrics(data, group, truth)
                use = group & np.isin(light, [1, 4]) & (angle >= MOUSE) & (angle < 2)
                visible = use & (np.hypot(*estimate.T) >= PIXEL)
                dot = (m * estimate).sum(1)
                state.update(
                    small_accepted=int(use.sum()),
                    small_aligned=int((use & (dot > 0)).sum()),
                    small_visible=int(visible.sum()),
                    small_visible_aligned=int((visible & (dot > 0)).sum()),
                )
                counts[f"{step}_{k}"] = state
        methods[item] = counts
    return {"adjacent": phase(y, pairs), "short": methods}


def process(row, folds, work, cp, storage):
    if used(storage) + row["bytes"] + 2**20 > BOUND:
        raise RuntimeError("Storage cap")
    with TemporaryDirectory(dir=work) as tmp:
        path = Path(tmp) / "input.mp4"
        meta, raw = vpt.scan(row["group"], row["shard"], folds, row["offset"])
        for k in ("bytes", "group", "start", "shard", "episode", "fold", "offset"):
            if meta[k] != row[k]:
                raise ValueError("Archive changed")
        meta["sha256"] = vpt.video(row, path)
        pairs, tracks, truth = replay(path, meta, cp)
        path.unlink()
    y, audit = vpt.actions(raw)
    meta["mouse_pose"] = audit
    return {"meta": meta, "summary": summarize(y, pairs, tracks, truth)}
