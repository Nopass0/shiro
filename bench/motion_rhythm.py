"""Estimate use of sprint during forward steps from a short earlier lesson.

Forecast a *rate*, not the exact key order. No images or query keys are used
for inference. A future W is a scoring mask, not known to the predictor.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench import motion_imprint as net
from bench import motion_imprint_pairs as pairs
from bench import motion_imprint_report as replay

LOCK = Path("reports/motion-rhythm-freeze.json")
REPORT = Path("reports/motion-rhythm-held.json")
PSEUDO = 20
SEED = 8871
BOOT = 4096
GATES = (
    "Lower W-conditioned Brier score on continuous eight-second continuation than both constant training mean and crossed earlier lesson.",
    "Lower tick-weighted absolute error on run share than both controls.",
    "Report paired recording-bootstrap intervals, coverage and later split halves. No use for changing actual game input.",
)


def count(keys):
    if keys.ndim != 2 or keys.dtype != np.uint8 or np.any(keys > 127):
        raise ValueError("Movement keys")
    walked = keys & 1 > 0
    sprint = keys & 32 > 0
    return (walked & sprint).sum(1), walked.sum(1)


def infer(keys, mean):
    runs, walk = count(keys)
    if not 0 < mean < 1:
        raise ValueError("Training prior")
    return (runs + PSEUDO * mean) / (walk + PSEUDO)


def comparison(prob, query):
    runs, walk = count(query)
    if prob.shape != runs.shape or not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError("Probability shape")
    return {
        "brier": runs * (1 - prob) ** 2 + (walk - runs) * prob**2,
        "share_mae": np.abs(walk * prob - runs),
    }


def interval(ids, weight, delta):
    n = int(ids.max()) + 1
    sample = np.random.default_rng(SEED).integers(0, n, (BOOT, n))

    def totals(values):
        return np.bincount(ids, weights=values, minlength=n)[sample].sum(1)

    w = totals(weight)
    mask = w > 0
    if not mask.any():
        return None
    return np.quantile(totals(delta)[mask] / w[mask], [0.025, 0.975]).round(6).tolist()


def score(keys, query, ids, mean):
    pred = infer(keys, mean)
    other = pred[net.different(ids)]
    rates = {
        "prior": np.full_like(pred, mean),
        "crossed": other,
        "demonstration": pred,
    }
    losses = {label: comparison(p, query) for label, p in rates.items()}
    runs, walk = count(query)
    if not walk.sum():
        raise ValueError("No forward steps")
    return {
        "pairs": len(keys),
        "pairs_with_forward": int(np.count_nonzero(walk)),
        "pairs_with_evidence": int(np.count_nonzero((walk > 0) & (count(keys)[1] > 0))),
        "walked": int(walk.sum()),
        "ran": int(runs.sum()),
        "values": {
            n: {k: round(float(v.sum() / walk.sum()), 6) for k, v in d.items()}
            for n, d in losses.items()
        },
        "improvements": {
            n: {
                k: interval(ids, walk, v - losses["demonstration"][k])
                for k, v in d.items()
            }
            for n, d in losses.items()
            if n != "demonstration"
        },
    }


def assess(keys, y, ids, mean):
    q = np.sum(y[:, :, :7] * (1 << np.arange(7)), axis=-1).astype("u1")
    trend = score(keys, q, ids, mean)
    values = trend["values"]
    return {
        "full": trend,
        "first": score(keys, q[:, :80], ids, mean),
        "second": score(keys, q[:, 80:], ids, mean),
        "candidate": all(
            values["demonstration"][k] < values[n][k]
            for n in ("prior", "crossed")
            for k in ("brier", "share_mae")
        ),
    }


def signature():
    return {
        "replay_lock": pairs.sha(replay.LOCK),
        "code": pairs.sha(Path(__file__)),
        "support_smoothing": PSEUDO,
        "seed": SEED,
        "bootstrap": BOOT,
        "purpose": "Exploratory second endpoint locked after VPT streaming started, before viewing the held results.",
        "conditions": list(GATES),
    }


def lock(work):
    if LOCK.exists() or replay.REPORT.exists():
        raise ValueError("Already frozen or results exist")
    _, support, _, _ = net.read(work, "train")
    runs, walk = count(support)
    p = int(runs.sum()) / int(walk.sum())
    _, keys, q, ids = net.read(work, "dev")
    net.dump(
        LOCK,
        {
            **signature(),
            "prior": p,
            "support_counts": [int(runs.sum()), int(walk.sum())],
            "dev": assess(keys, q, ids, p),
        },
    )


def held(folder, output):
    config = json.loads(LOCK.read_bytes())
    if output.exists() or any(config[k] != v for k, v in signature().items()):
        raise ValueError("Frozen configuration")
    test = json.loads(replay.REPORT.read_bytes())
    if test["lock"] != pairs.sha(replay.LOCK) or len(test["episodes"]) != len(
        replay.TEST
    ):
        raise ValueError("Independent recording list")
    examples = []
    for row, case in zip(test["episodes"], replay.TEST, strict=True):
        replay.check(row, case)
        _, keys, y = pairs.read(folder, row)
        examples.append((keys, y))
    ids = np.repeat(np.arange(len(examples)), [len(x) for x, _ in examples])
    k, q = map(np.concatenate, zip(*examples, strict=True))
    result = assess(k, q, ids, config["prior"])
    net.dump(
        output, {"lock": pairs.sha(LOCK), "source": pairs.sha(replay.REPORT), **result}
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--output", type=Path, default=REPORT)
    a = p.parse_args()
    if a.freeze:
        lock(a.work)
    else:
        held(a.work, a.output)


if __name__ == "__main__":
    main()
