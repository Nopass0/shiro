"""Episode-level analysis for the expanded human-action recordings.

Development tunes the decision thresholds and returns a locked configuration.
Testing requires a matching dev record. There are no test-time label updates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from bench.motion_early import stats
from bench.motion_eval import apply, dump, load, output, tune
from bench.train_motion import episodes, metric
from shira.motion import decode

ORIGINAL = Path("data/vpt_manifest.json")
EXTRA = Path("data/vpt_expanded.json")
CURRENT = Path("models/motion.npz")
CALIBRATION = Path("reports/motion_dev.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index(paths):
    lookup = {}
    videos = set()
    actions = set()
    for group, path in paths.items():
        for row in json.loads(path.read_bytes()):
            name = row["episode"]
            if (
                name in lookup
                or row["sha256"] in videos
                or row["actions_sha256"] in actions
            ):
                raise ValueError("episode or digest overlap")
            if row["part"] not in ("train", "dev", "test") or (
                row["part"] == "test"
            ) != (row["fold"] == "test"):
                raise ValueError("invalid publisher split")
            lookup[name] = (group, row)
            videos.add(row["sha256"])
            actions.add(row["actions_sha256"])
    return lookup


def held(values, begin, low, high):
    """Hold decisions in the uncertainty band until causal evidence reverses."""
    if high < low or not 0 <= low <= high <= 1:
        raise ValueError("invalid cutoffs")
    idx = np.arange(len(values))
    start = np.zeros(len(values), bool)
    start[begin] = True
    above = (values >= high) & ~start
    last = np.maximum.accumulate(np.where(above | (values < low) | start, idx, 0))
    return above[last]


def predict(keys, angles, decision, begins, band):
    if not 0 <= band <= 0.25:
        raise ValueError("invalid hysteresis band")
    if band:
        state = keys.copy()
        for j in [0, 4]:
            cut = decision["keys"][j]
            active = held(
                keys[:, j], begins, max(0.0, cut - band), min(1.0, cut + band)
            )
            # Only alter the threshold comparison for W and jump. Carry
            # an active key across the band, without increasing its confidence
            # over an opposing key outside the band.
            state[:, j] = np.where(
                active, np.maximum(keys[:, j], cut), np.minimum(keys[:, j], cut - 1e-5)
            )
        keys = state
    k, a = apply(keys, angles, decision)
    k[begins, :7] = 0
    a[begins] = 0
    return k, a


def intervals(slices, seed=828831):
    rng = np.random.default_rng(seed)
    a = np.array(slices, dtype=np.int64)
    reps = a[rng.integers(0, len(a), (10000, len(a)))].sum(axis=1)
    f1 = 2 * reps[:, 0] / np.maximum(1, reps[:, 1] + reps[:, 2])
    return np.quantile(f1, [0.025, 0.975]).round(6).tolist()


def evaluate(rows, d, band=0.0, detail=False):
    begin = np.cumsum([0] + [len(r[1]) for r in rows[:-1]]).tolist()
    y, keys, angles = map(np.concatenate, zip(*(r[1:] for r in rows), strict=True))
    k, a = predict(keys, angles, d, begin, band)
    s = stats(y, k, a, begin)
    s["rise_mean"] = np.mean(s["rising"], axis=1).round(6).tolist()
    if detail:
        episodes0 = []
        for (meta, *_), i, j in zip(rows, begin, [*begin[1:], len(y)], strict=True):
            r = metric(y[i:j], k[i:j], a[i:j], 0.5)
            episodes0.append(
                {
                    "episode": meta["episode"],
                    "frames": j - i,
                    "triple": r["forward_jump_turn"],
                    "double": r["forward_turn"],
                    "yaw": r["yaw"],
                }
            )
        counts = [r["triple"][1:] for r in episodes0]
        s["episode_interval"] = intervals(counts)
        s["episodes"] = episodes0
    return s


def locked(path, weights):
    r = json.loads(path.read_bytes())
    if r["part"] != "dev" or sha(weights) != r["weights"]:
        raise ValueError("invalid calibration")
    return r["decision"]


def audit(source, weights, part, decision, manifest, out, trial=False):
    torch.set_num_threads(1)
    if part not in ("dev", "test") or (
        part == "test" and (decision is None or trial or manifest is None)
    ):
        raise ValueError("test needs fixed thresholds and a pinned test manifest")
    if out.exists():
        raise FileExistsError("run reports must have a fresh filename")
    parts = {"original": ORIGINAL, "expanded": EXTRA}
    if part == "test":
        parts["unseen"] = manifest
    table = index(parts)
    model = load(weights)
    observations = []
    subset = {"original": [], "extra": []}
    expected = {key for key, (_, row) in table.items() if row["part"] == part}
    seen = set()
    for meta, x, y in episodes(source, part):
        name = meta["episode"]
        if (
            name not in expected
            or name in seen
            or meta != table[name][1]
            or len(y) != meta["count"]
        ):
            raise ValueError("unverified feature provenance")
        seen.add(name)
        k, a = decode(output(model, x))[:2]
        item = (meta, y, k, a)
        observations.append(item)
        subset["original" if table[name][0] == "original" else "extra"].append(item)
    if expected != seen or not all(subset.values()):
        raise ValueError("incomplete development or test cache")
    record = {
        "part": part,
        "weights": sha(weights),
        "manifests": {k: sha(p) for k, p in parts.items()},
    }
    if decision is not None:
        d = locked(decision, weights)
        record["calibration"] = sha(decision)
    else:
        d = tune(*map(np.concatenate, zip(*(r[1:] for r in observations), strict=True)))
    record["decision"] = d
    record["export"] = hashlib.sha256(dump(model, d)).hexdigest()
    for key, items in [("combined", observations), *subset.items()]:
        s = evaluate(items, d, detail=True)
        record[key] = s
        print(
            key,
            {
                k: s[k]
                for k in (
                    "frames",
                    "w",
                    "jump",
                    "yaw",
                    "double",
                    "triple",
                    "macro",
                    "rise_mean",
                    "idle",
                    "objective",
                )
            },
            flush=True,
        )
    if trial:
        record["diagnostic_only"] = {
            str(width): evaluate(observations, d, width)
            for width in (0.02, 0.05, 0.10, 0.15)
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8") as fp:
        json.dump(record, fp, ensure_ascii=False, indent=2)
        fp.write("\n")


def compare(a, b):
    if a["part"] != b["part"] or a["manifests"] != b["manifests"]:
        raise ValueError("incomparable test populations")
    paired = {}
    for key in ["combined", "original", "extra"]:
        scores = []
        for x, y in zip(a[key]["episodes"], b[key]["episodes"], strict=True):
            if (
                x["episode"] != y["episode"]
                or x["frames"] != y["frames"]
                or x["triple"][-1] != y["triple"][-1]
            ):
                raise ValueError("misaligned comparison")
            scores.append([x["triple"][1:], y["triple"][1:]])
        matrix = np.array(scores, dtype=np.int64)

        def effect(batch):
            rates = 2 * batch[..., 0] / np.maximum(1, batch[..., 1] + batch[..., 2])
            return rates[..., 1] - rates[..., 0]

        rng = np.random.default_rng(415067)
        draw = matrix[rng.integers(0, len(matrix), (10000, len(matrix)))].sum(axis=1)
        shifts = effect(draw)
        paired[key] = {
            "n": len(matrix),
            "paired_effect": round(float(effect(matrix.sum(axis=0))), 6),
            "episode_bootstrap_95": np.quantile(shifts, [0.025, 0.975])
            .round(6)
            .tolist(),
            "improved_episodes": int((effect(matrix) > 0).sum()),
            "worse_episodes": int((effect(matrix) < 0).sum()),
            "unchanged": int((effect(matrix) == 0).sum()),
        }
    return paired


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=CURRENT)
    p.add_argument("--part", choices=("dev", "test"), default="dev")
    p.add_argument("--decision", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument(
        "--trial", action="store_true", help="also compare dev-only hysteresis bands"
    )
    p.add_argument("--out", type=Path, required=True)
    audit(**vars(p.parse_args()))
