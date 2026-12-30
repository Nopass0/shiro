"""Personalize a 12-action Timing policy from 160 support frames, then erase memory."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench.motion_coach import SCORE, SHOW, UNIT, summarize
from bench.motion_early import edge_counts, events
from bench.personal_timing import (
    BASE,
    CONFIG,
    LOCK,
    MODELS,
    OFF,
    QUIET,
    ROLES,
    SOURCES,
    corrected,
    parameters,
    prepare,
    select,
    solve,
    support_stats,
    windows,
)
from bench.react import DECISION
from bench.react_choose import realize
from bench.react_search import build, evaluate, inputs, reset

FIXED = Path("reports/motion-personal-freeze.json")
DEV = Path("reports/motion-personal-dev.json")
SPLIT = Path("reports/motion-personal-held.json")
CONTROLLER = Path("integrations/motion/src/dev/shiro/motion/Controller.java")
SEED = 226716
REPLICATIONS = 4096
SIDES = dict(OFF, side=1.0)


def signature():
    refs = [
        *SOURCES.values(),
        LOCK,
        BASE,
        CONFIG,
        CONTROLLER,
        Path("bench/personal_timing_java.py"),
        Path("bench/CoachCheck.java"),
        Path("integrations/motion/tests/Replay.java"),
        Path("shira/motion.py"),
        *(
            Path(f"bench/{f}.py")
            for f in (
                "personal_timing",
                "personal_timing_report",
                "motion_coach",
                "motion_early",
                "train_motion",
                "motion_study",
                "motion_eval",
                "react",
                "react_choose",
                "react_cache",
                "react_joint",
                "react_search",
            )
        ),
        Path("bench/react_score.cpp"),
        DEV,
        *(MODELS / (name + suffix) for name in ROLES for suffix in (".bin", ".npz")),
    ]

    def digest(path):
        raw = path.read_bytes()
        if path.suffix not in (".npz", ".bin"):
            raw = raw.replace(b"\r\n", b"\n")
        return hashlib.sha256(raw).hexdigest()

    return {
        "files": {str(p.as_posix()): digest(p) for p in refs},
        "splits": {
            part: {
                "episodes": len(select(part)),
                "pairs": sum(
                    len(list(windows(row["count"]))) for row in select(part).values()
                ),
            }
            for part in ("dev", "held")
        },
        "support": SHOW,
        "query": SCORE,
        "gap": UNIT - SCORE - SHOW,
        "seed": SEED,
        "draws": REPLICATIONS,
    }


def dump(path, report):
    with path.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


def grid():
    yield OFF
    yield SIDES
    for gain, ridge, pair, side in product(
        (0.25, 0.65, 1.0, 1.5, 2.5), (1.0, 8.0, 20.0), (False, True), (0.0, 1.0)
    ):
        yield {"gain": gain, "ridge": ridge, "pair": pair, "side": side, "cap": 1.25}


def starts(n):
    return list(range(0, n * SCORE, SCORE))


def fit(fn, data, policy):
    x, y, names, _ = data
    offsets = support_stats(x[:, 0], y[:, 0, :, :7])
    truth = y[:, 1].reshape(-1, 11)
    rows = []
    parameters_fixed = parameters(policy)
    for spec in grid():
        group, old = corrected(x[:, 1], solve(offsets, spec))
        metrics, _ = evaluate(
            fn, inputs(group, old, truth), starts(len(x)), parameters_fixed
        )
        rows.append({"spec": spec, "metrics": metrics})
    best = max(rows, key=lambda row: row["metrics"]["objective"])
    return {
        "episodes": len(set(names)),
        "pairs": len(x),
        "criterion": "React objective on the 160-frame prediction windows. First ties kept.",
        "baseline": rows[0],
        "selected": best,
        "candidates": rows,
    }


def infer_actions(fn, x, bias, policy):
    raw, old = corrected(x, bias)
    # The C++ runner also supports grading, but the inference API accepts
    # no labels at all. Its internal scorer receives a dummy zero matrix.
    _, act = evaluate(
        fn,
        inputs(raw, old, np.zeros((len(raw), 11), "f")),
        starts(len(x)),
        parameters(policy),
    )
    k, a = reset(realize(old, act), starts(len(x)))
    return k.reshape(-1, SCORE, 9), a.reshape(-1, SCORE, 2)


def other_episode(names):
    """Negative control. Different public episode for every support window."""
    n = len(names)
    groups, counts = np.unique(names, return_counts=True)
    if len(groups) < 2 or counts.max() * 2 > n:
        raise ValueError("Unbalanced negative control")
    donor = np.roll(np.arange(n), int(counts.max()))
    if np.any(names[donor] == names):
        raise ValueError("Cross-episode donor mismatch")
    return donor


def paired_counts(k, a, truth, names):
    """One independent resampling unit per recorded episode, never per frame."""
    shape = (len(names), SCORE, 4)
    pred = events(k.reshape(-1, 9), a.reshape(-1, 2)).reshape(shape)
    gold = events(truth.reshape(-1, 11), truth[:, :, 9:].reshape(-1, 2)).reshape(shape)
    cells = []
    for ep in np.unique(names):
        keep = names == ep
        x, z = k[keep, :, :7] > 0.5, truth[keep, :, :7] > 0.5
        p, g = pred[keep], gold[keep]
        counts = []

        def add(v, w, counts=counts):
            counts.append([int((v & w).sum()), int(v.sum()), int(w.sum())])

        for j in range(7):
            add(x[:, :, j], z[:, :, j])
        for mask in ((), (0,), (0, 1)):
            px = p[:, :, 2:].copy()
            gx = g[:, :, 2:].copy()
            for j in mask:
                px &= p[:, :, j, None]
                gx &= g[:, :, j, None]
            add(px, gx)
        idle = ~g.any(2)
        counts.append([int((p.any(2) & idle).sum()), int(idle.sum()), 0])
        edges = edge_counts(p.reshape(-1, 4), g.reshape(-1, 4), starts(len(p)))
        counts.extend(edges.reshape(-1, 3).tolist())
        cells.append(counts)
    return np.array(cells, dtype=np.int32)


def values(count):
    scores = 2.0 * count[..., 0] / np.maximum(1, count[..., 1] + count[..., 2])
    return {
        "keys": scores[..., :7].mean(-1),
        "forward": scores[..., 0],
        "jump": scores[..., 4],
        "yaw": scores[..., 7],
        "double": scores[..., 8],
        "triple": scores[..., 9],
        "idle_rate": scores[..., 10] * 0.5,
        "exact": scores[..., 11:15].mean(-1),
        "onset_2": scores[..., 19:23].mean(-1),
    }


def compare(a, b):
    if a.shape != b.shape or len(a) < 2:
        raise ValueError("Expected the same held episodes")
    sample = np.random.default_rng(SEED).integers(len(a), size=(REPLICATIONS, len(a)))
    # Use multiplicities to cap peak memory.
    weights = np.stack([np.bincount(row, minlength=len(a)) for row in sample])

    def pooled(m):
        return values((weights @ m.reshape(len(m), -1)).reshape(REPLICATIONS, -1, 3))

    left, right = pooled(a), pooled(b)
    return {
        k: np.quantile(left[k] - right[k], [0.025, 0.5, 0.975]).round(6).tolist()
        for k in left
    }


def assess(fn, data, policy, spec):
    from bench.motion_coach import decision

    x, y, names, _ = data
    stat = support_stats(x[:, 0], y[:, 0, :, :7])
    mine = solve(stat, spec)
    donor = other_episode(names)
    reports = {}
    counts = {}
    for method, bias in [
        ("Timing", solve(stat, OFF)),
        ("Sides", solve(stat, SIDES)),
        ("Unrelated", tuple(v[donor] for v in mine)),
        ("QuietLesson", None),
        ("Personal", mine),
    ]:
        if bias is None:
            # Prior shipped behaviour when a lesson is explicitly armed.
            regular = solve(stat, SIDES)[1]
            k, a = decision(
                x[:, 1, :, 16:25], x[:, 1, :, 25:], DECISION, regular[:, None, :]
            )
        else:
            k, a = infer_actions(fn, x[:, 1], bias, policy)
        reports[method] = summarize(k, a, y[:, 1], names)
        counts[method] = paired_counts(k, a, y[:, 1], names)
        pooled = values(counts[method].sum(0))
        if abs(pooled["triple"] - reports[method]["triple"][0]) > 1e-5:
            raise ValueError("Invalid aggregate")
    return {
        "spec": spec,
        "auxiliary": QUIET,
        "windows": len(x),
        "records": len(set(names)),
        "groups": reports,
        "personal_minus": {
            name: compare(counts["Personal"], v)
            for name, v in counts.items()
            if name != "Personal"
        },
    }


def joint_choice(development):
    """Prefer one set of constants for both shipped variants of Timing."""
    records = [development[p]["candidates"] for p in ROLES]
    candidates = []
    for batch in zip(*records, strict=True):
        if any(row["spec"] != batch[0]["spec"] for row in batch):
            raise ValueError("Unmatched personalization grid")
        value = float(np.mean([row["metrics"]["objective"] for row in batch]))
        candidates.append((value, batch[0]["spec"]))
    best = max(candidates, key=lambda pair: pair[0])
    return {
        "criterion": "Maximum mean development React objective over both Timing variants.",
        "mean_objective": round(best[0], 7),
        "spec": best[1],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=["dev", "freeze", "held"])
    p.add_argument("roots", type=Path, nargs="*")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.part == "freeze":
        dump(args.out or FIXED, signature())
        return
    if len(args.roots) == 0:
        p.error("Supply the prepared VPT feature roots")
    result = {}
    if args.part == "held":
        if signature() != json.loads(FIXED.read_bytes()):
            raise ValueError("Held protocol changed")
        locked = json.loads(DEV.read_bytes())
        result["protocol"] = hashlib.sha256(
            FIXED.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
    with TemporaryDirectory() as d:
        fn = build(Path(d))
        for policy in ROLES:
            data = prepare(args.roots, args.part, policy)
            if args.part == "dev":
                report = fit(fn, data, policy)
                print(policy, report["selected"], flush=True)
            else:
                spec = locked["shared"]["spec"]
                report = assess(fn, data, policy, spec)
                for name, res in report["groups"].items():
                    print(policy, name, res["keys_f1"], res["utility"], flush=True)
            result[policy] = report
            del data
    if args.part == "dev":
        result["shared"] = joint_choice(result)
    dump(args.out or (DEV if args.part == "dev" else SPLIT), result)


if __name__ == "__main__":
    main()
