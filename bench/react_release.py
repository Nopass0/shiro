"""Lock dev selection, export the causal controller and score a separate set."""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path

import numpy as np
import torch

from bench.motion_early import stats
from bench.motion_eval import apply, dump, load
from bench.react import BASE, DECISION, base, read, sha, summary
from bench.react_cache import FAMILIES, files
from bench.react_choose import realize
from bench.react_joint import classify, dataset
from bench.react_search import reference, reset

MODELS = Path("models/motion")
LOCK = Path("reports/motion_reaction_dev.json")
TEST = Path("reports/motion_reaction_test.json")
OPTIONS = (
    "adam-fast",
    "joint-fast",
    "joint-vision",
    "adam-vision",
    "joint-now",
    "joint-simple",
)
CANDIDATES = tuple(f"{k}-{s}" for k in OPTIONS for s in ("fixed", "pulse"))


def binary(path, pars):
    """Append timing adapter to a version-2 controller in Java array order."""
    with np.load(path, allow_pickle=False) as f:
        cfg = json.loads(f["config"].tobytes())
        if cfg["base"] != sha(BASE) or cfg["method"] != "fast":
            raise ValueError(
                "this deployment only supports the recurrent delta adapter"
            )
        header = struct.pack(">5i", 0x4A544D31, 374, cfg["width"], 40, 12)
        fields = [np.array(pars), cfg["event_weight"], f["mean"], f["inv"]]
        for k in (0, 2, 4):
            fields.extend([f[f"{k}.weight"], f[f"{k}.bias"]])
        vector = np.concatenate([np.asarray(v, "f").ravel() for v in fields])
    if not np.isfinite(vector).all() or len(pars) != 12 or np.abs(vector).max() > 100:
        raise ValueError("unsupported timing weights")
    raw = dump(load(BASE), DECISION)
    return b"SMT2" + raw[4:] + header + vector.astype(">f4").tobytes()


def report(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
        encoding="utf8",
    )


def freeze(cache, lock=LOCK):
    if lock.exists() or TEST.exists():
        raise FileExistsError("refuse to replace an existing evaluation protocol")
    results = {}
    first = None
    for name in CANDIDATES:
        a = json.loads((cache / (name + ".json")).read_text())
        model = a["model"]
        if a["sha256"] != sha(cache / (model + ".npz")):
            raise ValueError("different trained policy")
        r = a["finalists"][0]
        if first is None:
            first = a["baseline"]
        if first != a["baseline"]:
            raise ValueError("inconsistent baseline")
        results[name] = {
            "train": a["training"],
            "sha256": a["sha256"],
            "dev": a["checked"],
            "params": r["params"],
            "selection_score": r["value"],
            "iterations": a["iterations"],
            "search_seed": a["seed"],
            "action_rounding_count": a["rounding"],
        }
    sorted_keys = sorted(results, key=lambda k: -results[k]["selection_score"])
    selected = {
        "primary": sorted_keys[0],
        "other_optimizer": next(
            k
            for k in sorted_keys
            if results[k]["train"]["opt"] != results[sorted_keys[0]]["train"]["opt"]
        ),
    }
    if any(
        results[k]["train"]["method"] != "fast" or not k.endswith("-pulse")
        for k in selected.values()
    ):
        raise ValueError(f"chosen model requires a different exporter: {selected}")
    selected["fixed"] = selected["primary"].removesuffix("-pulse") + "-fixed"
    for tag, folder in (("primary", "timing"), ("other_optimizer", "timing_alternate")):
        k = selected[tag]
        src = cache / (k.removesuffix("-pulse") + ".npz")
        target = MODELS / (folder + ".npz")
        shutil.copyfile(src, target)
        release = target.with_suffix(".bin")
        release.write_bytes(binary(target, results[k]["params"]))
        results[k]["binary"] = sha(release)
    result = {
        "policy": "argmax bench.react_search.penalty on dev. Confirm primary against Quiet. Descriptive alternatives keep training recipe except optimizer or omit the previous-output term with separately tuned cuts. No episode or action data from the new holdout enter optimization.",
        "part": "dev",
        "inputs": {k: sha(v) for k, v in files(FAMILIES).items()},
        "base": sha(BASE),
        "decision": DECISION,
        "baseline": first,
        "new_sample": "reaction",
        "seed_resample": 9345,
        "draws": 10000,
        "metrics": [
            "triple",
            "double",
            "yaw",
            "idle",
            "score",
            "objective",
            "onset_0",
            "onset_1",
            "onset_2",
        ],
        "selected": selected,
        "candidates": results,
    }
    report(lock, result)
    print(selected, sha(lock), flush=True)


def split_metrics(y, k, look, starts, info):
    r = stats(y, k, look, starts)
    r["rising_avg"] = np.mean(r["rising"], axis=1).round(6).tolist()
    parts = {}
    for (ep, n), first in zip(info["episodes"], starts, strict=True):
        end = first + n
        step = stats(y[first:end], k[first:end], look[first:end], [0])
        parts[ep] = {
            s: step[s]
            for s in (
                "frames",
                "score",
                "objective",
                "idle",
                "double",
                "triple",
                "yaw",
                "idle_counts",
                "rising_counts",
            )
        }
    r["episodes"] = parts
    return r


def compare(baseline, current, reps, seed):
    # Resample paired episodes and pool counts again for event and idle rates.
    # F1 of signed turns is available separately as an episode-mean statistic.
    base = baseline["episodes"]
    trials = current["episodes"]
    assert list(base) == list(trials)
    idx = np.random.default_rng(seed).integers(0, len(base), (reps, len(base)))

    def draw(r):
        pieces = list(r.values())
        rise = np.array([v["rising_counts"] for v in pieces], np.float64)[idx].sum(1)
        exact = 2 * rise[..., 0] / np.maximum(1, rise[..., 1] + rise[..., 2])
        idle = np.array([v["idle_counts"] for v in pieces])[idx].sum(1)
        vectors = {"idle": idle[:, 0] / np.maximum(1, idle[:, 1])}
        for i in range(3):
            vectors["onset_" + str(i)] = exact[:, i].mean(1)
        for m in ("score", "objective", "triple", "double", "yaw"):
            vectors[m + "_episode_mean"] = np.array([v[m] for v in pieces])[idx].mean(1)
        return vectors

    before, after = draw(base), draw(trials)
    return {
        k: np.quantile(after[k] - before[k], [0.025, 0.5, 0.975]).round(6).tolist()
        for k in before
    }


def score(cache, part):
    torch.set_num_threads(1)
    d = json.loads(LOCK.read_text())
    if d["base"] != sha(BASE) or d["inputs"] != {
        k: sha(v) for k, v in files(FAMILIES).items()
    }:
        raise ValueError("protocol mismatch")
    data, y, starts = dataset(cache, part)
    meta = read(cache, part)[3]
    old = base(data[1])
    result = {
        "lock": sha(LOCK),
        "part": part,
        "n": len(y),
        "episodes": len(starts),
        "notes": "Causal replay at 20 Hz. Exclude starts from onset metrics. First output neutral. Paired episode bootstrap 2.5%, 50%, 97.5%. Episodes can be correlated. All decisions from the same footage. No actions delivered to a game.",
    }
    baseline = split_metrics(y, *reset(apply(*old, DECISION), starts), starts, meta)
    result["baseline"] = baseline
    print("quiet", summary(baseline), flush=True)
    for tag, candidate in d["selected"].items():
        path = MODELS / (
            "timing_alternate.npz" if tag == "other_optimizer" else "timing.npz"
        )
        params = d["candidates"][candidate]
        if sha(path) != params["sha256"]:
            raise ValueError("adapter mismatch")
        if tag != "fixed":
            released = path.with_suffix(".bin")
            if sha(released) != params["binary"] or released.read_bytes() != binary(
                path, params["params"]
            ):
                raise ValueError("export hash mismatch")
        raw, _ = classify(path, data)
        actions = reference(raw, old, starts, params["params"])
        metrics = split_metrics(y, *reset(realize(old, actions), starts), starts, meta)
        if part == "dev":
            for key, value in params["dev"].items():
                if metrics[key] != value:
                    raise ValueError(f"development mismatch {key}")
        metrics["intervals"] = compare(
            baseline, metrics, d["draws"], d["seed_resample"]
        )
        metrics["model"] = candidate
        result[tag] = metrics
        print(tag, candidate, summary(metrics), flush=True)
    if part == "reaction":
        if TEST.exists() and json.loads(TEST.read_text()) != result:
            raise ValueError("different result for locked holdout")
        report(TEST, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["freeze", "dev", "reaction"])
    p.add_argument("cache", type=Path)
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.cache)
    else:
        score(a.cache, a.action)
