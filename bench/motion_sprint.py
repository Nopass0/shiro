"""A small post-demonstration sprint calibrator. Training and dev only.

The old per-key adaptation is retained. This extra gate may remove a proposed
sprint only. Its inputs are a few demonstration statistics and the ordinary
sprint score. No held labels, future game observations or world IDs are inputs.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench import motion_coach as coach
from bench import motion_impulse_cache as source
from bench.motion_study import locked, sha
from bench.personal_timing_report import dump

cache = source.cache
DEV = Path("reports/motion-sprint-dev.json")
P = 0.275
FLOOR = np.log(P / (1 - P))
FIELDS = (
    "one",
    "no_sprint",
    "root_sprint",
    "root_forward",
    "log_sprint",
    "log_forward",
    "residual",
    "expected",
    "root_jump",
    "walk",
    "margin",
    "raw",
    "forward",
    "jump",
    "will_jump",
    "strafe",
)
BLOCKS = (
    (0, 1, 10),
    (0, 1, 3, 10),
    (0, 1, 2, 3, 10),
    (0, 1, 4, 5, 10),
    (0, 1, 4, 5, 6, 10),
    (0, 1, 4, 5, 6, 10, 12, 13, 14, 15),
    tuple(range(len(FIELDS))),
)


@dataclass
class Examples:
    margin: np.ndarray
    proposed: np.ndarray
    truth: np.ndarray
    probabilities: np.ndarray
    buttons: np.ndarray
    ids: np.ndarray
    walk: np.ndarray
    jump: np.ndarray


def train_records(root):
    """Use only original full-rate demonstrations with all 160 frames."""
    samples = []
    for row in cache.known("train"):
        frames, labels, _ = source.load(root, row)
        z = frames[:, 0]
        for step in (1, 2):
            # Adjacent and delayed queries can overlap other training pairs.
            # They never overlap the support within a pair or evaluation data.
            ok = np.all(z["age"][:-step] == 0, axis=1)
            for i in np.flatnonzero(ok):
                pair = [i, i + step]
                samples.append((row["episode"], z[pair], labels[pair]))
    ids, data, y = map(np.asarray, zip(*samples, strict=True))
    p = 1 / (1 + np.exp(-data["raw"][..., :9].astype("f")))
    # Two unused mouse-interaction bits are never training features.
    p[..., 7:9] = 0
    mouse = np.zeros((*p.shape[:3], 2), "f")
    return (p, mouse, y, ids, locked(coach.CONFIG, coach.MODEL)), data["age"][:, 1] == 0


def develop_records(path):
    """Raw frozen Quiet logits, with 160 support, 20 unused, 160 query."""
    items = coach.sample(path, "dev")
    k, _, _, ids, _ = items
    rows = {
        r["episode"]: r
        for file in cache.SOURCES
        for r in json.loads(file.read_bytes())
        if r["part"] == "dev"
    }
    with np.load(path, allow_pickle=False) as saved:
        if not (
            set(ids) == set(rows)
            and all(row["fold"] == "train" for row in rows.values())
            and {(i, int(t)) for i, t in zip(ids, saved["t"], strict=True)}
            == {
                (i, t)
                for i, row in rows.items()
                for t in range(0, row["count"] - coach.UNIT + 1, coach.UNIT)
            }
        ):
            raise ValueError("Wrong development partition")
    return items, np.ones(k.shape[:1] + k.shape[2:3], bool)


def example(data, moving):
    k, m, y, groups, cut = data
    if cut["keys"][5] != P or k.shape[1:] != (2, 160, 9):
        raise ValueError("Wrong decision model")
    # Use the original seven independent thresholds for exploration only.
    # A new test must run the actual joint W/jump/turn model.
    support = k[:, 0]
    correction = coach.adjust(support, y[:, 0], "flat", 8.0, 0.65, 1.25)
    proposal, _ = coach.decision(k[:, 1], m[:, 1], cut, correction)
    proposal *= moving[..., None]
    norm = np.clip(k[:, 1, :, 5], 1e-7, 1 - 1e-7)
    margin = np.log(norm / (1 - norm)) + correction[:, 0, 5, None] - FLOOR
    if np.any((margin < -0.0001) & (proposal[..., 5] > 0)):
        raise ValueError("Wrong sprint margin")
    return Examples(
        margin,
        proposal[..., :7].astype(bool),
        y[:, 1, :, :7].astype(bool),
        support[..., :7],
        y[:, 0, :, :7],
        groups,
        k[:, 1, :, 0],
        k[:, 1, :, 4],
    )


def design(data):
    s = data.buttons[:, 1:]
    n = s[..., 5].sum(1)
    f = s[..., 0].sum(1)
    p = data.probabilities[:, 1:, 5]
    m = p.sum(1)
    offset = np.clip((m - n) * 0.65 / (8 + (p * (1 - p)).sum(1)), -1.25, 1.25)
    stats = np.stack(
        [
            np.ones(len(n)),
            n == 0,
            np.sqrt(n / 159),
            np.sqrt(f / 159),
            np.log1p(n),
            np.log1p(f),
            offset,
            m / 159,
            np.sqrt(s[..., 4].sum(1) / 159),
            (f - n) / 159,
        ],
        axis=-1,
    )
    frame = np.stack(
        [
            data.margin,
            data.margin + offset[:, None],
            data.walk,
            data.jump,
            data.proposed[..., 4].astype(float),
            data.proposed[..., 2] | data.proposed[..., 3],
        ],
        axis=-1,
    )
    return np.concatenate(
        (np.broadcast_to(stats[:, None], (*data.margin.shape, stats.shape[-1])), frame),
        axis=-1,
    )


def fit(data, x, indices, ridge, secondary):
    requested = data.proposed[..., 5]
    target = data.truth[..., 5][requested].astype(float)
    ok = data.proposed == data.truth
    ok[..., 5] = True
    weight = np.where(ok.all(-1)[requested], 1.0, secondary)
    a = x[..., indices][requested]
    coefficients = np.zeros(len(indices), float)
    for _ in range(20):
        p = 1 / (1 + np.exp(-a @ coefficients))
        grad = a.T @ (weight * (p - target)) + ridge * coefficients
        hess = a.T @ ((weight * p * (1 - p))[:, None] * a) + ridge * np.eye(
            len(coefficients)
        )
        coefficients -= np.linalg.solve(hess, grad)
        if np.max(np.abs(grad)) < 1.0e-6:
            break
    return coefficients


def summary(proposed, truth, veto):
    """Keys only. All ticks, including cold starts, count."""
    remove = proposed[..., 5] & veto
    active = truth.any(-1)
    moving = truth.sum(-1) >= 2
    k = proposed.copy()
    k[..., 5] &= ~veto
    exact = (k == truth).all(-1)

    def f1(x, y):
        return round(float(2 * (x & y).sum() / max(1, x.sum() + y.sum())), 7)

    return {
        "exact": round(float(exact.mean()), 7),
        "active_exact": round(float((exact & active).sum() / max(1, active.sum())), 7),
        "sprint_f1": f1(k[..., 5], truth[..., 5]),
        "multi_f1": round(
            float(
                2
                * (exact & moving).sum()
                / max(1, moving.sum() + (k.sum(-1) >= 2).sum())
            ),
            7,
        ),
        "forward_jump_sprint_f1": f1(
            k[..., 0] & k[..., 4] & k[..., 5],
            truth[..., 0] & truth[..., 4] & truth[..., 5],
        ),
        "removed": int(remove.sum()),
        "lost_true": int((remove & truth[..., 5]).sum()),
    }


def convert(coef):
    """Fold fitted logits and the dev operating point into three floats."""
    bias, zero, _, forward, slope = coef
    if slope <= 0 or forward >= 0:
        raise ValueError("Nonmonotone rejection")
    return np.asarray(
        [
            FLOOR + (np.log(0.4 / 0.6) - bias - zero) / slope,
            -forward / slope,
            0.4 / slope,
        ],
        dtype="f",
    )


def threshold(parameters, fwd, sprint, expected):
    """Absolute adjusted sprint logit cut, -infinity means no change."""
    base, gain, relax = np.asarray(parameters, "f")
    return np.where(
        (np.asarray(fwd) > 0) & (np.asarray(sprint) == 0),
        base
        + gain * np.log1p(np.asarray(fwd, "f"))
        - relax * (np.asarray(expected) < 2),
        -np.inf,
    )


def gates(data, features, weights):
    q = data.margin
    s = data.buttons
    never = s[..., 5].sum(1) == 0
    fwd = s[:, 1:, 0].sum(1)
    expected = data.probabilities[:, 1:, 5].sum(1)
    allowed = (never & (fwd > 0))[:, None]
    lp = features[..., BLOCKS[3]] @ weights
    low = (expected < 2)[:, None]
    leap = data.proposed[..., 4]

    def cut(p):
        return np.log(p / (1 - p))

    return {
        "none": np.zeros_like(q, bool),
        "fixed": allowed & (q < 1.25),
        "p35": allowed & (lp < cut(0.35)),
        "p38": allowed & (lp < cut(0.38)),
        "p42": allowed & (lp < cut(0.42)),
        "skip_jump": allowed & (lp < cut(0.38)) & ~leap,
        "protect_jump": allowed & (lp < cut(0.38) - 0.35 * leap),
        "protect_more": allowed & (lp < cut(0.4) - 0.75 * leap),
        "require_evidence": allowed & (lp < cut(0.4)) & ~low,
        "weak_evidence": allowed & (lp < cut(0.4) - 0.4 * low),
        "weak_forward": allowed & (q < np.where(fwd[:, None] < 20, 0.7, 1.2)),
        "low_expected": allowed & (q < np.where(low, 0.7, 1.5)),
        "protect_both": allowed & (lp < cut(0.4) - 0.4 * low - 0.35 * leap),
    }


def probe(data, features, weights):
    choices = gates(data, features, weights)
    s = data.buttons
    expected = data.probabilities[:, 1:, 5].sum(1)
    lower = threshold(convert(weights), s[:, 1:, 0].sum(1), s[..., 5].sum(1), expected)
    literal = data.margin + FLOOR < lower[:, None]
    if np.any(data.proposed[..., 5] & (literal != choices["weak_evidence"])):
        raise ValueError("Compiled threshold mismatch")

    def score(v):
        return summary(data.proposed, data.truth, v)

    changed = data.proposed.copy()
    changed[..., 5] &= ~literal
    diff = (changed == data.truth).all(-1).astype(int) - (
        data.proposed == data.truth
    ).all(-1)
    episodes = np.array([diff[data.ids == key].sum() for key in sorted(set(data.ids))])
    return {
        "episodes": sorted(set(data.ids)),
        "pairs": len(s),
        "ticks": literal.size,
        "proposed_sprint": int(data.proposed[..., 5].sum()),
        "active_gate_lessons": int(np.isfinite(lower).sum()),
        "cases": {name: score(veto) for name, veto in choices.items()},
        "exact_change_by_recording": {
            "improved": int((episodes > 0).sum()),
            "worse": int((episodes < 0).sum()),
            "tied": int((episodes == 0).sum()),
            "worst_net": int(episodes.min()),
        },
    }


def develop(root, validation):
    train = example(*train_records(root))
    dev = example(*develop_records(validation))
    if set(train.ids) & set(dev.ids):
        raise ValueError("Overlapping data")
    x, d = design(train), design(dev)
    candidates = []
    for block, ridge, secondary in itertools.product(
        range(len(BLOCKS)), (6, 180), (1.0, 0.35)
    ):
        indices = BLOCKS[block]
        coef = fit(train, x, indices, ridge, secondary)
        scores = d[..., indices] @ coef
        for cut in (0.35, 0.42, 0.49):
            veto = scores < np.log(cut / (1 - cut))
            run = summary(dev.proposed, dev.truth, veto)
            candidates.append(
                {
                    "block": block,
                    "ridge": ridge,
                    "secondary": secondary,
                    "cut": cut,
                    **run,
                }
            )
    best = max(candidates, key=lambda r: r["sprint_f1"])
    if (best["block"], best["ridge"], best["secondary"]) != (3, 180, 0.35):
        raise ValueError("Unexpected calibration")
    weights = fit(train, x, BLOCKS[3], 180, 0.35)
    return {
        "source": sha(coach.MODEL),
        "head": "Frozen seven-key Quiet proxy for exploration only. Fresh full JVM needed for evaluation.",
        "training": "21 training episodes at 20 Hz, adjacent and 160-tick delayed disjoint support and query per pair. Pairs may overlap other training pairs.",
        "selection": "84 exploratory logistic fits and cuts. Choose highest proxy sprint F1. Then compare 12 guarded dev modes and take weak_evidence for simultaneous action quality and few recording-level losses. One more idle lesson control. Never change a demonstration containing a sprint, only remove sprint requests.",
        "fields": FIELDS,
        "blocks": BLOCKS,
        "sweep": candidates,
        "coefficients": weights.tolist(),
        "compiled": convert(weights).tolist(),
        "train": probe(train, x, weights),
        "dev": probe(dev, d, weights),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("coach_dev", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    result = develop(a.cache, a.coach_dev)
    dump(a.out, result)
    print(result["compiled"], result["dev"]["cases"]["weak_evidence"])
