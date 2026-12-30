"""Freeze the best single model and a two-vote candidate before evaluation."""

from __future__ import annotations

import argparse
import itertools
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from bench.brake_compare import load
from bench.brake_transfer import check, predict, rank, read
from shira.brake import Brake
from shira.prefix import PACKET


def mix(scores, names, method):
    if len(names) == 1:
        return scores[names[0]]
    stack = np.stack([scores[n] for n in names])
    return stack.min(0) if method == "min" else stack.mean(0)


def freeze(data, values):
    trials = []
    for size in (1, 2):
        for ids in itertools.combinations(sorted(values), size):
            for method in ["mean", "min"][:size]:
                v = mix(values, ids, method)
                for hold in (1, 2, 3, 4):
                    q = check(data, v, hold)
                    trials.append({"ids": list(ids), "method": method, **q})

    def key(v):
        return rank(v), len(v["ids"]), v["method"], v["ids"]

    return sorted(trials, key=key)


def archive(path, item, files):
    keys = item["ids"]
    arrays = {
        "count": np.int32(len(keys)),
        "method": np.int32(item["method"] == "min"),
        "cut": np.float32(item["cut"]),
        "hold": np.int32(item["hold"]),
        "rev": np.int32(1),
    }
    for i, name in enumerate(keys):
        for key, value in load(files[name]).arrays().items():
            arrays[f"m{i}_{key}"] = value
    np.savez_compressed(path, **arrays)


def probe(path):
    model = Brake(path)
    x = np.random.default_rng(7645).integers(-2800, 2800, (1200, PACKET), dtype="<i2")
    duration = []
    for i, pcm in enumerate(x):
        start = time.process_time_ns()
        val = model.step(pcm)
        end = time.process_time_ns()
        if not np.isfinite(val):
            raise ValueError("numerics")
        if i >= 100:
            duration.append((end - start) * 1e-3)
    return {
        "size": path.stat().st_size,
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "step_cpu_us_p50_p95_p99": np.percentile(duration, [50, 95, 99])
        .round(2)
        .tolist(),
    }


def summarize(d, values, policies):
    out = {}
    for k, q in policies.items():
        scores = mix(values, q["ids"], q["method"])
        out[k] = check(d, scores, q["hold"], q["cut"], details=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("packets", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--models", nargs="+", type=Path, required=True)
    p.add_argument("--skip", type=Path, required=True)
    p.add_argument("--export", type=Path)
    p.add_argument("--selection", type=Path)
    p.add_argument(
        "--sets", nargs="+", default=["test", "golos", "gtts", "validation", "english"]
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    files = {}
    reports = []
    for folder in a.models:
        rows = json.loads((folder / "fit.json").read_text())
        for row in rows:
            f = folder / (row["tag"] + ".npz")
            if (
                row["tag"] in files
                or sha256(f.read_bytes()).hexdigest() != row["sha256"]
            ):
                raise ValueError("Mismatched model")
            files[row["tag"]] = f
            reports.append(row)
    hashes = {r["tag"]: r["sha256"] for r in reports}
    skip = json.loads(a.skip.read_text(encoding="utf-8"))["excluded"]
    out = {"hashes": hashes}
    if not a.selection:
        if not a.export:
            raise ValueError("export folder is required")
        a.export.mkdir(exist_ok=True, parents=True)
        data = read(a.packets / "dev.npz", skip)
        values = {
            k: np.load(f.with_suffix(".npy"), allow_pickle=False)
            for k, f in files.items()
        }
        for k, v in values.items():
            np.testing.assert_allclose(v, predict(load(files[k]), data), atol=3e-5)
        candidates = freeze(data, values)
        policies = {
            name: next(q for q in candidates if len(q["ids"]) == n)
            for n, name in ((1, "single"), (2, "pair"))
        }
        artifacts = {}
        for name, q in policies.items():
            file = a.export / (name + ".npz")
            archive(file, q, files)
            artifacts[name] = probe(file)
        policies.update(
            {key: next(q for q in candidates if q["ids"] == [key]) for key in files}
        )
        out.update(
            {
                "train": reports,
                "policies": policies,
                "export": artifacts,
                "skip": skip,
                "candidate_count": len(candidates),
                "dev": summarize(data, values, policies),
            }
        )
        print(policies["single"], policies["pair"], flush=True)
    else:
        fixed = json.loads(a.selection.read_text(encoding="utf-8"))
        if hashes != fixed["hashes"] or skip != fixed["skip"] or a.export:
            raise ValueError("fixed training inputs required")
        out["selection_hash"] = sha256(a.selection.read_bytes()).hexdigest()
        for name in a.sets:
            if name not in ("test", "golos", "gtts", "validation", "english"):
                raise ValueError(name)
            d = read(a.packets / (name + ".npz"))
            values = {k: predict(load(f), d) for k, f in files.items()}
            out[name] = summarize(d, values, fixed["policies"])
            print(
                name,
                [(k, x["correct"], x["false"], x["p50"]) for k, x in out[name].items()][
                    :2
                ],
                flush=True,
            )
            del d, values
    a.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
