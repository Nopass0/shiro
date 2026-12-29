"""Dev-only grid for onset recognition. Freezes a rule before the new video sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from bench.motion_early import events, stats
from bench.motion_eval import apply
from bench.react import DECISION, base, predict, read, sha, summary
from bench.react_dev import correct, score_vector


def evaluate(z, cfg):
    return score_vector(
        None, z, lead=cfg["lead"], dual=cfg["dual"], change=cfg["change"]
    )


def generate():
    for name, dual, lead, change in [
        ("direct", 0.0, 0.0, 0.0),
        ("factor", 1.0, 0.0, 0.0),
        ("early", 1.0, 0.50, 0.0),
        ("indicate", 1.0, 0.0, 0.28),
        ("turn", 1.0, 0.0, 0.55),
        ("hybrid", 0.5, 0.32, 0.16),
    ]:
        yield {"name": name, "dual": dual, "lead": lead, "change": change}


def shortlist(y, begins, key, aim, bound=0.148):
    g = events(y, y[:, 9:])
    v = events(key, aim)
    idle = ~g.any(-1)
    error = v[idle].any(-1).mean()
    if error > bound:
        return False
    gt = (g[:, 0] & g[:, 1])[:, None] & g[:, 2:]
    pr = (v[:, 0] & v[:, 1])[:, None] & v[:, 2:]
    f1 = 2 * (pr & gt).sum() / max(1, pr.sum() + gt.sum())
    return f1 >= 0.42


def grid(a):
    torch.set_num_threads(1)
    x, y, b, _ = read(a.cache, "dev")
    old = base(x)
    ref = stats(y, *apply(*old, DECISION), b)
    out = {"quiet": ref, "runs": []}
    best = ref["objective"]
    for path in a.weights:
        z, cfg = predict(x, b, path)
        for rule in generate():
            v = evaluate(z, rule)
            for cut in (0.38, 0.415, 0.45, 0.49):
                for yaw in (0.33, 0.365, 0.40, 0.435, 0.47, 0.505):
                    threshold = [cut, cut - 0.035, yaw, yaw]
                    k, look = correct(old, v, threshold)
                    if not shortlist(y, b, k, look):
                        continue
                    measure = stats(y, k, look, b)
                    run = {
                        "name": path.stem,
                        "weights": sha(path),
                        "cfg": cfg,
                        "rule": rule,
                        "threshold": threshold,
                        "dev": measure,
                    }
                    out["runs"].append(run)
                    if measure["objective"] > best:
                        best = measure["objective"]
                        print(
                            path.stem,
                            rule["name"],
                            cut,
                            yaw,
                            summary(measure),
                            flush=True,
                        )
            a.out.write_text(json.dumps(out, indent=1) + "\n")
        print(path.stem, len(out["runs"]), "admitted", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    grid(p.parse_args())
