"""Select thresholds without touching test. Compare latency on common hits only."""

from __future__ import annotations

import argparse
import itertools
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from bench.brake_fit import Net, dataset, infer, measure


def load(file):
    model = Net().eval()
    with np.load(file, allow_pickle=False) as z:
        v = {k: torch.from_numpy(z[k]) for k in z if z[k].ndim > 0}
    params = {
        "head.weight": v["head"],
        "head.bias": v["bias"],
        "out.weight": v["out"],
        "out.bias": v["end"],
    }
    for i in range(len(model.layers)):
        for k, t in zip(
            "wbst",
            ("conv.weight", "conv.bias", "norm.weight", "norm.bias"),
            strict=True,
        ):
            value = v[k + str(i)]
            params[f"layers.{i}.{t}"] = value.permute(0, 2, 1) if k == "w" else value
    model.load_state_dict(params)
    return model


def first(d, v, cut, hold):
    hit = (v >= cut) & d["mask"]
    for _ in range(hold - 1):
        hit[:, 1:] &= hit[:, :-1].copy()
        hit[:, 0] = False
    has = hit.any(1)
    at = d["dt"][np.arange(len(v)), hit.argmax(axis=1)]
    good = has & d["target"] & (at >= 96) & (at <= d["duration"] + 320)
    return np.where(good, at, np.nan), has & ~good


def paired(lag):
    result = []
    for a, b in itertools.combinations(lag, 2):
        common = np.isfinite(lag[a]) & np.isfinite(lag[b])
        x, y = lag[a][common], lag[b][common]
        summary = {}
        if len(x):
            summary = {
                "p50_ms": np.round([np.median(x), np.median(y)], 1).tolist(),
                "a_faster": int((x < y).sum()),
                "b_faster": int((y < x).sum()),
                "tie": int((x == y).sum()),
                "a_minus_b_ms": float(np.median(x - y)),
            }
        result.append({"a": a, "b": b, "common": len(x), **summary})
    return result


def choose(d, logits):
    trials = []
    for take in (1, 2):
        for labels in itertools.combinations(logits, take):
            for method in ["mean", "min"][:take]:
                a = np.stack([logits[k] for k in labels])
                z = a.mean(0) if method == "mean" else a.min(0)
                for h in (1, 2, 3, 4):
                    val = np.where(d["mask"], z, -np.inf)
                    for _ in range(h - 1):
                        val[:, 1:] = np.minimum(val[:, 1:], val[:, :-1].copy())
                        val[:, 0] = -np.inf
                    bad = float(val[~d["target"]].max())
                    cut = round(max(2.95, bad + 0.50), 4)
                    row = measure(d, z, cut, h)
                    trials.append(
                        {
                            "names": list(labels),
                            "op": method,
                            "peak_negative": round(bad, 4),
                            "dev": row,
                        }
                    )
    best = min(
        trials,
        key=lambda r: (
            r["dev"]["rank"] + 15 * len(r["names"]),
            r["dev"]["p95"],
            r["dev"]["cut"],
        ),
    )
    return best, trials


def groups(d, z, cut, hold):
    v, bad = first(d, z, cut, hold)
    out = {}
    for k in np.unique(d["kind"]):
        mask = d["kind"] == k
        x = v[mask & np.isfinite(v)]
        out[str(k)] = {
            "correct": len(x),
            "expected": int(d["target"][mask].sum()),
            "controls": int((~d["target"][mask]).sum()),
            "false": int(bad[mask].sum()),
            "p50": float(round(np.median(x), 1)) if len(x) else None,
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("experiment", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--selection", type=Path)
    p.add_argument("--export", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    report = json.loads((a.experiment / "report.json").read_text(encoding="utf8"))
    feats = a.features / ("test.npz" if a.selection else "dev.npz")
    d = dataset(feats)
    scores = {}
    times = {}
    summary = {}
    for row in report:
        name = row["tag"]
        file = a.experiment / (name + ".npz")
        assert sha256(file.read_bytes()).hexdigest() == row["sha256"]
        scores[name] = z = infer(load(file), d)
        if not a.selection:
            np.testing.assert_allclose(z, np.load(file.with_suffix(".npy")), atol=5e-5)
        cut = row["best"]["cut"]
        h = row["best"]["hold"]
        times[name] = first(d, z, cut, h)[0]
        summary[name] = measure(d, z, cut, h)
        print(
            name,
            summary[name]["correct"],
            summary[name]["wrong"],
            summary[name]["median"],
            flush=True,
        )
    if not a.selection:
        winner, trials = choose(d, scores)
        out = {"winner": winner, "trials": trials}
    else:
        winner = json.loads(a.selection.read_text(encoding="utf8"))["winner"]
        out = {
            "winner": winner,
            "selection_sha": sha256(a.selection.read_bytes()).hexdigest(),
        }
    print(winner, flush=True)
    names = winner["names"]
    cut, h = winner["dev"]["cut"], winner["dev"]["hold"]
    a0 = np.stack([scores[k] for k in names])
    v = a0.mean(0) if winner["op"] == "mean" else a0.min(0)
    times["selected"] = first(d, v, cut, h)[0]
    summary["selected"] = measure(d, v, cut, h)
    out.update(
        {"scores": summary, "paired": paired(times), "detail": groups(d, v, cut, h)}
    )
    a.out.write_text(
        json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    if a.export and not a.selection:
        arrays = {
            "count": np.int32(len(names)),
            "method": np.int32(winner["op"] == "min"),
            "cut": np.float32(cut),
            "hold": np.int32(h),
            "rev": np.int32(1),
        }
        for i, name in enumerate(names):
            net = load(a.experiment / (name + ".npz"))
            for key, val in net.arrays().items():
                arrays[f"m{i}_{key}"] = val
        np.savez_compressed(a.export, **arrays)


if __name__ == "__main__":
    main()
