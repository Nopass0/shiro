"""Tune the optional head on held-out *development* people and rooms.

The traditional general-purpose head remains the fallback. Optimisation
explicitly counts false promotions that would reach the watch threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from bench.vocal_frames import ESC, Data, encode
from shira.events import GROUPS, SPEECH, primary
from shira.sound_tags import Tags

CLASSES = (
    (tuple(range(13, 19)), (23,), (42,), (43,), (44,), (45,)) + GROUPS[:5] + GROUPS[6:]
)
CODE = np.full(522, -1, dtype="i4")
for key, group in enumerate(CLASSES):
    CODE[list(group)] = key
CODE[list(SPEECH)] = 15
ROOT = Path("runs/vocal/full")


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def generate(tag, part):
    # Each recording contributes a pooled example and its observable frames.
    # Windows in the ambient set follow the actual rational recorder.
    with np.load("data/cache/streamed.npz", allow_pickle=False) as z:
        ambient_rows = z["rows"]
        ambient = z["x"]
    ambient_rows = ambient_rows[ambient_rows[:, 0] == 4]
    inside = (part.source == 0) | (part.source == 3)
    mask = np.repeat(inside, part.count)
    masks = mask & ((part.energy >= -1.3) | np.repeat(part.source == 3, part.count))
    stream_y = part.frames()[masks]
    flat = np.concatenate([ambient[lo:hi, 1:] for _, _, lo, hi in ambient_rows])
    means = part.mean[part.source != 3]
    truth = np.concatenate(
        [
            part.labels[part.source != 3],
            stream_y,
            np.repeat(ESC[ambient_rows[:, 1]], ambient_rows[:, 3] - ambient_rows[:, 2]),
        ]
    )
    groups = np.concatenate(
        [
            part.source[
                part.source != 3
            ],  # 0 vocal means, 1 ambient means, 2 speech means
            np.where(stream_y == 16, 5, 3),  # 3 vocal frames, 5 background frames
            np.where(
                np.repeat(ambient_rows[:, 1], ambient_rows[:, 3] - ambient_rows[:, 2])
                == 10,
                6,
                4,
            ),
        ]
    )
    x = np.concatenate([means, part.samples[masks], flat]).astype("f")
    basew = read(Path("models/events.npz"))
    rows = []
    for block in np.array_split(x, 1 + len(x) // 384):
        feat = encode(block)
        scores = tag.posterior(feat)
        for y, f, post in zip(block[:, :521], feat, scores, strict=True):
            b = primary(y, f, basew)
            rule = tag.proposal(y, post, b)
            rows.append(
                [CODE[b[0]], b[1], *(rule if rule is not None else (-1, 0, 0, 0, 1))]
            )
    return truth, groups, np.array(rows, dtype="f").T


def stats(truth, source, details):
    key, oldp, mode, prob, evidence, gap, speech = details
    eligible = (mode >= 0) & ((mode != key) | (prob > oldp))
    result = []
    for vocal in [True, False]:
        mask = eligible & ((mode < 6) == vocal)
        baseline = (key == truth) & (truth < 15)

        def rate(value):
            return float(np.mean(value))

        def measure(group, actual, sel):
            return rate(actual[(source == group) & sel])

        group_whole = 0 if vocal else 1
        group_frames = 3 if vocal else 4
        cost = []
        grid = (
            (
                [0.36, 0.44, 0.52, 0.60, 0.68, 0.76, 0.84],
                [0.006, 0.018, 0.045, 0.08],
                [0.025, 0.10, 0.20],
                [0.42, 0.64, 0.82, 0.95],
            )
            if vocal
            else (
                [0.55, 0.65, 0.75, 0.84, 0.90, 0.95],
                [0.003, 0.009, 0.018, 0.036],
                [0.15, 0.30],
                [0.18, 0.38],
            )
        )
        all_true = np.ones(len(truth), bool)
        for minimum, support, margin, ceiling in product(*grid):
            use = (
                mask
                & (prob >= minimum)
                & (evidence >= support)
                & (gap >= margin)
                & (speech <= ceiling)
            )
            z = np.where(use, mode, key)
            hits = z == truth
            watch = use & (prob >= 0.38) & ((key != mode) | (oldp < 0.38))
            wrong = (~hits) & watch
            noise = rate(watch[source == 5])
            speech_error = rate(watch[source == 6])
            wrong_event = rate(wrong[(source == 3) | (source == 4)])
            plain = measure(group_whole, hits, all_true)
            frames = measure(group_frames, hits, all_true)
            # Discount changes across the vocal/environment boundary twice:
            # they replace a valid observation and may also issue a false alert.
            harmed = rate((baseline & ~hits)[(source == 3) | (source == 4)])
            cross = measure(4 if vocal else 3, wrong, all_true)
            score = (
                0.40 * plain
                + 0.60 * frames
                - 8.0 * noise
                - 15.0 * speech_error
                - 0.9 * wrong_event
                - 0.4 * harmed
                - 1.6 * cross
            )
            cost.append(
                {
                    "gate": [minimum, support, margin, ceiling],
                    "score": round(score, 7),
                    "pool": round(plain, 6),
                    "windows": round(frames, 6),
                    "speech_promoted": int(watch[source == 6].sum()),
                    "unlabelled_room_promoted": int(watch[source == 5].sum()),
                    "incorrect_activated_frames": int(
                        wrong[(source == 3) | (source == 4)].sum()
                    ),
                    "activated_frames": int(watch[(source == 3) | (source == 4)].sum()),
                }
            )
        counts = {
            str(i): int((source == i).sum()) for i in [group_whole, group_frames, 5, 6]
        }
        result.append(
            {
                "sweep": len(cost),
                "counts": counts,
                "before": [
                    round(rate(baseline[source == i]), 5)
                    for i in (group_whole, group_frames)
                ],
                "winner": max(
                    cost, key=lambda item: (item["score"], *item["gate"][:3])
                ),
            }
        )
    return result


def tune(folder, path):
    summary = json.loads((folder / "summary.json").read_text())
    key = summary["top"]
    modelpath = folder / key / "head.npz"
    w = read(modelpath)
    tags = Tags(w)
    print("tuning", key, flush=True)
    ds = Data()
    valid = ds.view(1)
    out = stats(*generate(tags, valid))
    w["gate"] = np.array([x["winner"]["gate"] for x in out], dtype="f")
    np.savez(path, **w)
    rep = {
        "vocal": out[0],
        "environment": out[1],
        "run": key,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    print(json.dumps(rep, ensure_ascii=False), flush=True)
    (folder / "gate.json").write_text(json.dumps(rep, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    tune(a.folder, a.output)
