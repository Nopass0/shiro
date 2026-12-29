"""Paired CPU experiments on synchronized Minecraft controls.

Only the 40 dev episodes select among the trained variants. Compare an extra
four epochs of training with exactly four epochs with the added loss. The
second program mode uses a different directory of 32 publisher test episodes.
It cannot re-tune either policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from bench.motion_early import events
from bench.motion_eval import dump, load, output
from bench.motion_study import compare, evaluate, index, locked, predict, sha
from bench.train_motion import episodes
from shira.motion import decode

DATA = Path("data")
OUT = Path("reports")
BASE = Path("runs/mc/extended")
COMPACT = (
    "w",
    "jump",
    "yaw",
    "double",
    "triple",
    "macro",
    "idle",
    "objective",
    "rise_mean",
    "idle_counts",
)
STANDARD = ("continue4", "controlb", "controlc", "controld")
JOINT = ("shared48", "shared48b", "shared48c", "shared48d")
EXPERIMENTS = (
    "innovation4",
    "delayed4",
    "innovationB4",
    "residualb",
    "residualc",
    "shared16",
    "shared45",
    "sharedjoint",
)
SEEDS = (27188, 18501, 19321, 368721)


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def compact(row):
    return {k: row[k] for k in COMPACT}


def effect(x):
    """Rows end in [baseline, probe] x [hits, n proposed, n real]."""
    rates = 2 * x[..., 0] / np.maximum(1, x[..., 1] + x[..., 2])
    return rates[..., 1] - rates[..., 0]


def clustered(pairs, key):
    """Draw whole episodes once per replicate and share the draw across seeds."""
    anchor = None
    tensors = []
    for ctrl, other in pairs:
        ids = [
            [(r["episode"], r["frames"], r[key][-1]) for r in group["episodes"]]
            for group in (ctrl, other)
        ]
        if anchor is None:
            anchor = ids[0]
        if ids[1] != anchor or ids[0] != anchor:
            raise ValueError("episode pairing changed")
        m = np.array(
            [[r[key][1:] for r in z["episodes"]] for z in (ctrl, other)], dtype=np.int64
        )
        tensors.append(m.transpose(1, 0, 2))
    m = np.asarray(tensors)
    rng = np.random.default_rng(45213)
    draws = rng.integers(0, len(anchor), (10000, len(anchor)))
    deltas = np.stack([effect(s[draws].sum(axis=1)) for s in m], axis=-1)
    seeds = rng.integers(0, len(m), deltas.shape)
    values = effect(m.sum(axis=1))
    return {
        "n_episodes": len(anchor),
        "paired_seed_effects": values.round(6).tolist(),
        "mean_effect": round(float(values.mean()), 6),
        "episodes_95": np.quantile(deltas.mean(axis=1), [0.025, 0.975])
        .round(6)
        .tolist(),
        "episodes_and_seeds_95": np.quantile(
            np.take_along_axis(deltas, seeds, axis=1).mean(axis=1), [0.025, 0.975]
        )
        .round(6)
        .tolist(),
    }


def dev(base):
    trials = {}
    rows = {}
    ref = read(base / STANDARD[0] / "report.json")
    identity = (
        "train",
        "dev",
        "lr",
        "epochs",
        "frames",
        "init_sha256",
        "batch",
        "optimizer",
        "forecast",
        "coupled",
    )
    for name in (*STANDARD, *JOINT, *EXPERIMENTS):
        path = base / name
        r = read(path / "report.json")
        if any(r[k] != ref[k] for k in identity):
            raise ValueError(f"unmatched training controls in {name}")
        trial = read(
            base / ("dNeg.json" if name == "innovationB4" else name + "-study.json")
        )
        if sha(path / "motion.npz") != trial["weights"] or trial["part"] != "dev":
            raise ValueError("fitted sequence changed")
        if any(
            t["decision"] != trial["decision"]
            for t in r["history"]
            if t["epoch"] == r["best"]
        ):
            raise ValueError("decision threshold mismatch")
        trials[name] = trial
        rows[name] = {
            "seed": r["seed"],
            "epoch": r["best"],
            "weights": trial["weights"],
            "loss": r["criterion"],
            **compact(trial["combined"]),
        }
    pairs = []
    for a, b, seed in zip(STANDARD, JOINT, SEEDS, strict=True):
        if rows[a]["seed"] != rows[b]["seed"] or rows[a]["seed"] != seed:
            raise ValueError("unpaired seeds")
        compare(trials[a], trials[b])
        pairs.append((trials[a]["combined"], trials[b]["combined"]))
    winner = max(JOINT, key=lambda n: rows[n]["objective"])
    control = max(STANDARD, key=lambda n: rows[n]["objective"])
    groups = {"control": STANDARD, "joint": JOINT}
    means = {
        k: {
            field: round(float(np.mean([rows[name][field] for name in names])), 6)
            for field in COMPACT
            if field not in ("rise_mean", "idle_counts")
        }
        for k, names in groups.items()
    }
    return {
        "matched": {k: ref[k] for k in identity[2:]},
        "train": len(ref["train"]),
        "dev": len(ref["dev"]),
        "manifests": trials[winner]["manifests"],
        "seeds": SEEDS,
        "train_and_dev": digest([ref["train"], ref["dev"]]),
        "trial": rows,
        "average": means,
        "clustered": {k: clustered(pairs, k) for k in ("triple", "double", "yaw")},
        "selection": "maximum development objective separately in each matched group",
        "control": control,
        "joint": winner,
        "base": compact(read(OUT / "motion_v2_dev.json")["combined"]),
        "first_24_optimizer": compare(
            read(base / "devAdam24.json"), read(base / "dev24.json")
        )["combined"],
    }


def audit(weights, decision, rows):
    model = load(weights)
    thresholds = locked(decision, weights)
    data = []
    for meta, x, y in rows:
        k, a = decode(output(model, x))[:2]
        data.append((meta, y, k, a))
    report = evaluate(data, thresholds, detail=True)
    for (_, y, k, a), s in zip(data, report["episodes"], strict=True):
        keys, angles = predict(k, a, thresholds, [0], 0)
        idle = ~events(y, y[:, 9:]).any(-1)
        extra = events(keys, angles).any(-1) & idle
        s["idle"] = [int(extra.sum()), int(idle.sum())]
    if (
        np.sum([s["idle"] for s in report["episodes"]], axis=0).tolist()
        != report["idle_counts"]
    ):
        raise AssertionError("idle count mismatch")
    return {
        "weights": sha(weights),
        "thresholds": thresholds,
        "binary": hashlib.sha256(dump(model, thresholds)).hexdigest(),
        "results": report,
    }


def idle_diff(a, b):
    data = np.array(
        [
            [s["idle"][0], t["idle"][0], s["idle"][1]]
            for s, t in zip(a["episodes"], b["episodes"], strict=True)
        ]
    )
    rng = np.random.default_rng(5915)
    rows = data[rng.integers(0, len(data), (10000, len(data)))].sum(1)
    delta = (data[:, 1] - data[:, 0]).sum() / max(1, data[:, 2].sum())
    return {
        "effect": round(float(delta), 6),
        "episode_interval": np.quantile(
            (rows[:, 1] - rows[:, 0]) / np.maximum(1, rows[:, 2]), [0.025, 0.975]
        )
        .round(6)
        .tolist(),
    }


def test(base, source, manifest, bundled=False):
    fixed = read(OUT / "motion_refine_dev.json")
    manifests = {
        "one": DATA / "vpt_manifest.json",
        "two": DATA / "vpt_expanded.json",
        "earlier": DATA / "vpt_expanded_test.json",
        "new": manifest,
    }
    catalog = index(manifests)
    held = list(episodes(source, "test"))
    if (
        not held
        or len({r["episode"] for r, _, _ in held}) != len(held)
        or len(held) != len(read(manifest))
    ):
        raise ValueError("wrong held-out cohort")
    for r, x, y in held:
        if (
            catalog[r["episode"]] != ("new", r)
            or len(x) != len(y)
            or len(y) != r["count"]
        ):
            raise ValueError("mismatched test data")
    models = {
        "base": audit(Path("models/motion-v2.npz"), OUT / "motion_v2_dev.json", held)
    }
    for k in ("control", "joint"):
        name = fixed[k]
        if bundled:
            prefix = Path("models/motion") / ("quiet" if k == "joint" else k)
            path, recipe = prefix.with_suffix(".npz"), prefix.with_suffix(".json")
        else:
            path, recipe = base / name / "motion.npz", base / (name + "-study.json")
        if sha(path) != fixed["trial"][name]["weights"]:
            raise ValueError("stale or changed model")
        models[k] = audit(path, recipe, held)
        if bundled and models[k]["binary"] != sha(prefix.with_suffix(".bin")):
            raise ValueError("packaged decisions differ")
    comparisons = {}
    for group in ("base", "control"):
        a, b = (models[j]["results"] for j in (group, "joint"))
        comparisons[group] = {
            **{key: clustered([(a, b)], key) for key in ("triple", "double", "yaw")},
            "idle": idle_diff(a, b),
        }
    return {
        "dev_sha256": sha(OUT / "motion_refine_dev.json"),
        "manifest": sha(manifest),
        "n": len(held),
        "models": models,
        "effects_vs": comparisons,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--source", type=Path)
    p.add_argument("--manifest", type=Path, default=DATA / "vpt_followup.json")
    p.add_argument(
        "--bundled",
        action="store_true",
        help="Evaluate the released pair using its frozen calibration",
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.part == "test" and not args.source:
        p.error("test requires --source with the follow-up features")
    if args.part == "dev" and args.bundled:
        p.error("--bundled is only used with test")
    torch.set_num_threads(1)
    report = (
        dev(args.base)
        if args.part == "dev"
        else test(args.base, args.source, args.manifest, bundled=args.bundled)
    )
    dest = args.out or OUT / f"motion_refine_{args.part}.json"
    with dest.open("x") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    print(report.get("average", report.get("effects_vs")))
