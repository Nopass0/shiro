"""Train on distinct VPT train-subset episodes; choose a conservative direction on dev only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bench import motion_periphery as flow
from bench import motion_periphery_fit as fit
from bench.personal_timing_report import dump

VARIANTS = ("short", "memory", "memory_wide")
LEVELS = (0.35, 0.45, 0.55, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
FLOORS = (0.05, 0.15, 0.25)
STUDY = flow.ROOT.parent / "reports/motion-periphery-fit.json"
SELECTOR = Path(__file__).resolve()
INDICATORS = ("idle", "hold", "multi")


def resettable_history(x, sizes):
    # Compact causal prefix statistics on 45 values. Never cross a recording.
    boundaries = np.cumsum([0, *sizes])
    if boundaries[-1] != len(x):
        raise ValueError("Mixed histories")
    width = 45
    if x.shape[1] != 3 * width:
        raise ValueError("Unexpected history width")
    now = x[:, :width]
    indices = np.arange(len(x))
    first = np.repeat(boundaries[:-1], sizes)
    history = []
    for start, end in ((1, 5), (5, 13)):
        # Use a double accumulator only for the prefix sum; rolling differences
        # are cast back to FP32. Padding with zeros matches the first frame.
        totals = np.zeros((len(x) + 1, width), np.float64)
        np.cumsum(now, axis=0, dtype=np.float64, out=totals[1:])
        right = np.maximum(first, indices + 1 - start)
        left = np.maximum(first, indices + 1 - end)
        mean = ((totals[right] - totals[left]) / (end - start)).astype("f")
        history.extend((mean, now - mean))
    return np.concatenate((x, *history), axis=1)


def config(name, base, lengths):
    if name not in VARIANTS:
        raise ValueError("Unknown configuration")
    return (
        base
        if name == "short"
        else {**base, "x": resettable_history(base["x"], lengths)}
    )


def width(name):
    return 48 if name == "memory_wide" else fit.HIDDEN


def lengths(rows):
    return [z["count"] - 1 for z in rows]


def class_counts(data, probs, thresholds):
    ans = {}
    for k, name in enumerate(fit.CLASSES):
        t = thresholds[name]
        valid = data["slots"]
        true = valid & data["label"][:, k]
        pred = valid & data["good"] & (probs[:, k] >= t)
        correct = pred & true
        tp = int(correct.sum())
        positive = int(true.sum())
        asked = int(pred.sum())
        ans[name] = {
            "actual": positive,
            "proposed": asked,
            "correct": tp,
            "precision": round(tp / max(1, asked), 6),
            "recall": round(tp / max(1, positive), 6),
            "f1": round(2 * tp / max(1, positive + asked), 6),
        }
    return ans


def classify_on_dev(data, p):
    levels = [round(i / 20, 2) for i in range(1, 20)]
    stats = [class_counts(data, p, dict.fromkeys(fit.CLASSES, t)) for t in levels]
    return {
        c: max(
            zip(levels, stats, strict=True),
            key=lambda pair: (pair[1][c]["f1"], pair[1][c]["precision"]),
        )[0]
        for c in fit.CLASSES
    }


def choose(data, network, policy):
    a, p = network
    allowed = (
        data["good"]
        & (fit.norm(data["point"]) >= 0.1)
        & (fit.norm(a) >= policy["length"])
        & (p[:, 0] >= policy["confidence"])
    )
    return a, allowed


def values(scores, base):
    # Compare at a common hypothetical 0.18 degree motion. Missing predictions
    # cost zero. Penalize low support even when conditional precision is high.
    ids = scores["any"]
    base = base["old"]["any"]
    gain = ids["all"]["gain_deg_sum"]
    combined = ids["small"]["aligned"]
    keep = combined / max(1, base["small"]["aligned"])
    ratio = ids["still"]["said"] / max(1, base["still"]["said"])
    rates = [scores[tag]["small"] for tag in INDICATORS]
    accurate = min(r["aligned"] / max(1, r["said"]) for r in rates)
    support = min(r["said"] for r in rates)
    missing = max(0, 1.15 - keep)
    cost = (
        900 * missing
        + 600 * max(0, ratio - 0.8)
        + 1300 * max(0, 0.78 - accurate)
        + max(0, 100 - support)
    )
    return {
        "min_rate": round(accurate, 6),
        "lowest_n": support,
        "still_fraction": round(ratio, 6),
        "small_fraction": round(keep, 6),
        "gain": round(gain, 4),
        "objective": round(gain + 0.02 * combined - cost, 4),
    }


def forecast(data, sizes):
    # For pair i the latest observation is i+1. To predict the movement from
    # i+1 to i+2, compare with the NEXT label. Never cross file boundaries.
    end = np.cumsum(sizes) - 1
    first = np.r_[0, end[:-1] + 1]
    out = {**data}
    for col in ("target", "unit", "label", *fit.TAGS):
        out[col] = np.empty_like(data[col])
        out[col][:-1] = data[col][1:]
        out[col][end] = 0
    out["slots"] = data["slots"].copy()
    out["slots"][end] = False
    if not np.all(out["target"][first] == data["target"][first + 1]):
        raise ValueError("Adjacent pair")
    return out


def run(args):
    pilot = args.pilot
    tk = flow.TRAIN[:4] if pilot else flow.TRAIN
    dk = flow.DEV[:2] if pilot else flow.DEV
    src, train = fit.load(args.work, tk)
    dev, rows = fit.load(args.work, dk)
    print("Rows", len(src["x"]), len(dev["x"]), flush=True)
    if any(r["fold"] != "train" for r in train + rows):
        raise ValueError("Split")
    if len({r["episode"] for r in train + rows}) != len(rows) + len(train):
        raise ValueError("Overlap")
    if args.forecast:
        src = forecast(src, lengths(train))
        dev = forecast(dev, lengths(rows))
    baseline = fit.basic(dev)
    candidates = {}
    winner = None
    for name in VARIANTS:
        data = config(name, src, lengths(train))
        held = config(name, dev, lengths(rows))
        weights, meta = fit.fit(data, 500 if pilot else fit.STEPS, hidden=width(name))
        del data
        net = fit.apply(weights, held["x"], hidden=width(name))
        t = classify_on_dev(held, net[1])
        info = {
            "fit": meta,
            "keys": class_counts(dev, net[1], t),
            "thresholds": t,
            "candidates": [],
        }
        best = None
        for confidence in LEVELS:
            for length in FLOORS:
                policy = {"model": name, "confidence": confidence, "length": length}
                z = fit.score(held, *choose(held, net, policy))
                gains = values(z, baseline)
                info["candidates"].append({**policy, **gains})
                if best is None or gains["objective"] > best["objective"]:
                    best = {**policy, **gains}
                    info["selected"] = best
                    info["scores"] = z
                if winner is None or gains["objective"] > winner["objective"]:
                    winner = {**policy, **gains}
                    args.output.write_bytes(weights)
        candidates[name] = info
        print(name, best, flush=True)
        print(fit.summaries(info["scores"]), flush=True)
    report = {
        "offset": int(args.forecast),
        "train": train,
        "dev": rows,
        "dev_baselines": baseline,
        "dev_candidates": candidates,
        "selected": winner,
    }
    dump(args.report, report)
    print("Chosen", winner, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--forecast", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
