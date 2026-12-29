"""Choose a no-action preview on validation only. No GUI action labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from bench.preview_fit import LAYERS, WIDTH, Net, data, decide, infer, metrics
from bench.preview_rows import TARGET
from shira.prefix import Step, shapes

DEFAULT = ("pAd208", "pSh208", "pAd256", "pSh256")
DIR = Path("runs/vocal")


def load(weights):
    params = {}
    with np.load(weights, allow_pickle=False) as z:
        for k in shapes():
            params[k] = z[k].copy()
    Step(params)
    net = Net()
    arrays = {
        "enter.weight": "enter",
        "enter.bias": "bias",
        "read.weight": "read",
        "read.bias": "out",
    }
    for i in range(LAYERS):
        for torch_name, letter in (
            ("conv.weight", "w"),
            ("conv.bias", "b"),
            ("norm.weight", "s"),
            ("norm.bias", "t"),
        ):
            arrays[f"mem.{i}.{torch_name}"] = f"{letter}{i}"
    state = {
        k: torch.from_numpy(
            params[v].transpose(0, 2, 1).copy() if ".conv.weight" in k else params[v]
        )
        for k, v in arrays.items()
    }
    net.load_state_dict(state)
    return params, net.eval()


def subtitles(d, p, cut, hold):
    # Stop has its own verified path and is never a provisional subtitle.
    p = p.copy()
    p[:, :, :2] = 0.0
    return decide(d, p, cut, hold)


def ordinary(d, key, tick, per_class=False):
    # Stop can contribute false positive penalties, not correct commands.
    known = d["key"].copy()
    known[known == 1] = 0
    return metrics({**d, "key": known}, np.where(key == 1, 0, key), tick, per_class)


def policy(d, p, cut, hold):
    key, at = subtitles(d, p, cut, hold)
    # Simulate first word shown. Original tracker remains active independently.
    fresh = (key > 0) & ((d["old"] == 0) | (d["at"] > at))
    key = np.where(fresh, key, d["old"])
    at = np.where(fresh, at, d["at"])
    return key, at


def tune(d, p):
    rows = []
    for hold in (1, 2, 3, 4):
        for cut in (
            0.92,
            0.94,
            0.95,
            0.96,
            0.97,
            0.98,
            0.99,
            0.992,
            0.995,
            0.997,
            0.999,
            0.9995,
            0.9998,
            0.99995,
        ):
            key, at = policy(d, p, cut, hold)
            m = ordinary(d, key, at)
            rows.append(
                {
                    "cut": cut,
                    "hold": hold,
                    **m,
                    "utility": round(
                        m["score"] - 9 * m["wrong"] - 14 * m["other_trigger"], 5
                    ),
                }
            )
    return max(rows, key=lambda r: r["utility"])


def run(folder, output, names, cache):
    torch.set_num_threads(1)
    arrays = {}
    summary = {}
    results = []
    x = data(cache, 1)
    baseline = ordinary(x, x["old"], x["at"], True)
    for name in names:
        params, net = load(folder / name / "preview.npz")
        r = json.loads((folder / name / "fit.json").read_bytes())
        r.pop("history")
        assert (
            hashlib.sha256((folder / name / "preview.npz").read_bytes()).hexdigest()
            == r["sha256"]
        )
        summary[name] = r
        arrays[name] = params, infer(net, x)
    for number in (1, 2):
        for ids in combinations(names, number):
            p = np.minimum.reduce([arrays[k][1] for k in ids])
            row = tune(x, p)
            # Require a clear improvement before paying twice for one packet.
            penalty = 18 * (number - 1)
            row.update(
                members=list(ids), net_utility=round(row["utility"] - penalty, 4)
            )
            results.append(row)
            print(
                ids,
                row["hold"],
                row["cut"],
                row["right"],
                row["wrong"],
                row["other_trigger"],
                row["median_ms"],
                row["net_utility"],
                flush=True,
            )
    chosen = max(results, key=lambda r: r["net_utility"])
    output.mkdir(parents=True, exist_ok=True)
    pack = {
        f"m{i}_{k}": v
        for i, name in enumerate(chosen["members"])
        for k, v in arrays[name][0].items()
    }
    net = output / "preview.npz"
    np.savez(
        net,
        **pack,
        count=len(chosen["members"]),
        hold=chosen["hold"],
        cut=float(chosen["cut"]),
    )
    report = {
        "sha256": hashlib.sha256(net.read_bytes()).hexdigest(),
        "steps_ms": 32,
        "params": sum(v.size for v in pack.values()),
        "width": WIDTH,
        "train": summary,
        "dev": {"earlier": baseline, "candidates": results, "selected": chosen},
    }
    (output / "select.json").write_text(json.dumps(report, indent=2) + "\n")
    print("selected", chosen)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+", default=DEFAULT)
    p.add_argument("--folder", type=Path, default=DIR)
    p.add_argument("--cache", type=Path, default=TARGET)
    p.add_argument("--output", type=Path, default=DIR / "screening")
    run(**vars(p.parse_args()))
