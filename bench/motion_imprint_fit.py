"""Fit a compact side-request classifier and select it on development replays."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bench import motion_imprint as net
from bench import motion_imprint_pairs as pairs

RIDGES = (1, 10, 100)
CUTS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
POLICIES = ("instant", "edge")


def solve(design, target, weight, ridge):
    # Newton iterations with an exact logistic Hessian. Normalize continuous
    # fields once and project the result back to the original input coordinates.
    mean = design.mean(0)
    scale = np.maximum(0.12, design.std(0))
    mean[0] = 0
    scale[0] = 1
    a = (design - mean) / scale
    p = np.zeros(a.shape[1])
    diag = np.full_like(p, ridge)
    diag[0] = 0.01
    for _ in range(24):
        estimate = 1 / (1 + np.exp(-np.clip(a @ p, -30, 30)))
        g = a.T @ (weight * (estimate - target)) + diag * p
        h = a.T @ ((weight * estimate * (1 - estimate))[:, None] * a) + np.diag(diag)
        step = np.linalg.solve(h, g)
        p -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    coef = p / scale
    coef[0] -= mean @ coef
    if not np.isfinite(coef).all() or np.abs(coef).max() > 100:
        raise ValueError("Bad coefficient")
    return coef


def examples(z, keys, y):
    features = []
    target = []
    weights = []
    truth = np.sum(y[:, :, :7] * (1 << np.arange(7)), axis=-1).astype("u1")
    notes = net.demo(z[:, 0], keys)
    for j, factor in ((0, 1.0), (1, 0.45), (2, 0.2), (3, 0.5)):
        rec = z[:, 2 + 2 * j]
        mask, x = net.inputs(rec, notes)
        others = (truth & net.LOCKED) == (rec["guard"] & net.LOCKED)
        same = (truth & 12) == (rec["guard"] & 12)
        reward = np.where(others, 1.0, 0.45)
        features.append(x[mask])
        target.append(same[mask].astype(float))
        weights.append(reward[mask] * factor)
    return tuple(map(np.concatenate, (features, target, weights)))


def diff(rec, k, y):
    old = rec["guard"]
    a = net.counts(y, old, rec["angle"])
    b = net.counts(y, k, rec["angle"])
    metrics = (
        "keys",
        "full",
        "active_exact",
        "joint_exact",
        "compound_exact",
        "jump_exact",
        "idle_command",
        "lateral_turn_exact",
    )
    delta = {n: int((b[n] - a[n]).sum()) for n in metrics}
    first = net.totals(a)
    last = net.totals(b)
    delta["side_f1"] = round(last["side_f1"] - first["side_f1"], 6)
    delta["joint_f1"] = round(last["joint_f1"] - first["joint_f1"], 6)
    return {**delta, **net.compare(rec, old, k, y)}


def measure(d):
    if d["removed"] == 0:
        return 0.0
    main = d["full"] + d["active_exact"] + 0.6 * d["keys"] + 1.8 * d["joint_exact"]
    penalty = (
        8 * min(0, d["compound_exact"])
        + 8 * min(0, d["jump_exact"])
        + 600 * min(0, d["side_f1"] + 0.005)
    )
    return main + penalty + 0.15 * (d["mistakes_removed"] - 2 * d["valid_removed"])


def selection(dev, coeff, protected):
    obs, demo, y, _ids = dev
    hist = net.demo(obs[:, 0], demo)
    modes = (0, 1, 2, 3)
    logits = [net.predict(obs[:, 2 + 2 * i], hist, coeff) for i in modes]
    best = None
    for kind in POLICIES:
        for gate in CUTS:
            cut = float(np.log(gate / (1 - gate)))
            tag = "protected-" + kind if protected else kind
            scores = {}
            for j in modes:
                q = obs[:, 2 + 2 * j]
                k = net.protected(q, logits[j] < cut, tag)
                scores[pairs.RATES[j]] = diff(q, k, y)
            value = (
                measure(scores["20"])
                + 0.25 * measure(scores["mixed"])
                + 0.16 * measure(scores["10"])
                + 0.07 * measure(scores["5"])
            )
            row = {
                "policy": tag,
                "threshold": gate,
                "cut": cut,
                "utility": round(value, 5),
                "dev": scores,
            }
            if best is None or value > best["utility"]:
                best = row
    return {**coeff, **best}


def summary(data, record):
    obs, demo, y, ids = data
    history = net.demo(obs[:, 0], demo)
    wrong = history[net.different(ids)]
    stats = {}
    for i, label in enumerate(pairs.RATES):
        cold = obs[:, 1 + 2 * i]
        lesson = obs[:, 2 + 2 * i]
        new = net.change(lesson, history, record)
        other = net.change(lesson, wrong, record)
        static = net.change(cold, np.zeros_like(history), record["base"])
        typical = net.change(lesson, np.zeros_like(history), record["base"])
        models = {
            "cold": (cold, cold["guard"]),
            "static": (cold, static),
            "lesson": (lesson, lesson["guard"]),
            "fixed": (lesson, typical),
            "other": (lesson, other),
            "adapted": (lesson, new),
        }
        current = {}
        for name, (rec, k) in models.items():
            net.verify(rec["guard"], k)
            current[name] = net.totals(net.counts(y, k, rec["angle"]))
        current["delta"] = diff(lesson, new, y)
        stats[label] = current
    return stats


def useful(d):
    return (
        d["full"] > 0
        and d["keys"] > 0
        and d["joint_exact"] > 0
        and d["compound_exact"] >= 0
        and d["jump_exact"] >= 0
        and d["side_f1"] >= -0.005
        and d["mistakes_removed"] >= 2 * d["valid_removed"]
        and d["idle_command"] <= 0
        and d["off_mask"] == 0
        and d["lateral_starts"] <= 0
    )


def onset(train, dev, coeff):
    best = None
    phases = []
    for z, keys, labels, _ids in (train, dev):
        u = z[:, 2]
        phases.append((u, labels, net.predict(u, net.demo(z[:, 0], keys), coeff)))
    for gate in CUTS:
        cut = float(np.log(gate / (1 - gate)))
        results = [
            diff(z, net.protected(z, logits < cut, "onset"), y)
            for z, y, logits in phases
        ]
        if not all(map(useful, results)):
            continue
        row = {
            **coeff,
            "policy": "onset",
            "threshold": gate,
            "cut": cut,
            "utility": round(measure(results[1]), 5),
            "train": {"20": results[0]},
            "dev": {"20": results[1]},
        }
        if best is None or row["utility"] > best["utility"]:
            best = row
    return best


def train(work, phase="onset"):
    train = net.read(work, "train")
    dev = net.read(work, "dev")
    x, y, w = examples(*train[:3])
    table = []
    trained = {}
    for family, fields in net.SECTIONS.items():
        for ridge in RIDGES:
            coef = np.zeros(len(net.NAMES))
            regularized = solve(x[:, fields], y, w, ridge)
            coef[list(fields)] = regularized
            params = {
                "family": family,
                "ridge": ridge,
                "coef": np.round(coef, 9).tolist(),
            }
            if phase == "onset":
                score = onset(train, dev, params)
            else:
                score = selection(dev, params, phase == "guard")
            if score is None:
                table.append({"family": family, "ridge": ridge, "utility": None})
                continue
            stamp = "base" if family == "base" else "personal"
            if stamp not in trained or score["utility"] > trained[stamp]["utility"]:
                trained[stamp] = score
            table.append(
                {k: v for k, v in score.items() if k not in ("coef", "dev", "train")}
            )
            print(family, ridge, score["utility"], score["dev"]["20"], flush=True)
    chosen = {**trained["personal"], "base": trained["base"]}
    return {
        "controller": pairs.OLD,
        "source": pairs.source(),
        "training": "Symmetric left/right calibration. No previous evaluation episode used.",
        "pairs": [len(train[0]), len(dev[0])],
        "episodes": {
            role: [r["episode"] for r in part] for role, part in pairs.known().items()
        },
        "features": net.NAMES,
        "training_events": len(y),
        "candidates": len(table)
        * len(CUTS)
        * (1 if phase == "onset" else len(POLICIES)),
        "leaderboard": table,
        "selected": chosen,
        "summary": summary(dev, chosen),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--phase", choices=("pilot", "guard", "onset"), default="onset")
    a = p.parse_args()
    result = train(a.work, a.phase)
    net.dump(a.report, result)
    print("selected", result["selected"]["family"], result["selected"]["ridge"])


if __name__ == "__main__":
    main()
