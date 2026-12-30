"""Compare the original decision with an out-of-domain veto-only detector."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .exemplar_foil import Bank, assess, read, stats
from .exemplar_set import OUT


def changes(old, new, state, cfg):
    top, other = new.logits(state)
    # A stricter option keeps a decision only when accepted twice for the same
    # location. The baseline frame list and exact labels must stay identical.
    assert np.array_equal(old.b["group"], new.b["group"])
    assert np.array_equal(old.b["target"], new.b["target"])
    assert np.array_equal(old.b["mode"], new.b["mode"])
    assert np.array_equal(old.b["single"], new.b["single"])
    d = new.direct & (other < cfg["limit"])
    h = new.hint & (top >= cfg["floor"]) & (other < cfg["limit"])
    if cfg["policy"] == "wider":
        d = new.strict & (new.rank["margin"] >= 0.12) & (other < cfg["limit"])

    def tally(a, dd, hh):
        return stats(a, dd, hh, a.truth)

    before = tally(old, old.direct, old.hint)
    after = tally(new, d, h)
    ret = {
        "n": old.n,
        "groups": len(set(old.b["group"])),
        "old": before,
        "with_grouping": tally(new, new.direct, new.hint),
        "with_detector": after,
        "details": assess(new, state, cfg),
    }

    def times(data):
        ms = data.b["cost"].sum(1)
        ms = ms[data.b["status"] >= 0]
        return [round(float(t), 4) for t in np.percentile(ms, [50, 95])]

    ret["median_p95_ms"] = {"old": times(old), "wide": times(new)}
    corr = (d | h) & new.truth
    right = (old.direct | old.hint) & old.truth
    mistakes = (d | h) & ~new.truth
    wrong = (old.direct | old.hint) & ~old.truth
    data = np.stack(
        [
            corr.astype(int) - right.astype(int),
            mistakes.astype(int) - wrong.astype(int),
        ],
        axis=1,
    )
    group, inv = np.unique(old.b["group"], return_inverse=True)
    sums = np.zeros((len(group), 2))
    np.add.at(sums, inv, data)
    m = np.bincount(inv)
    rng = np.random.default_rng(51203)
    draws = []
    for _ in range(50):
        boot = rng.integers(0, len(group), size=(100, len(group)))
        draws.append(sums[boot].sum(1) / m[boot].sum(1)[:, None])
    ret["delta"] = {
        "correct_and_false_per_trial": data.mean(0).tolist(),
        "grouped95": np.percentile(np.vstack(draws), [2.5, 97.5], axis=0).T.tolist(),
    }
    return ret


def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "reserve", "bootstrap"))
    p.add_argument("--model", type=Path, default=Path("models/foil.bin"))
    p.add_argument("--report", type=Path, default=Path("reports/foil-fit.json"))
    args = p.parse_args()
    d = json.loads(args.report.read_bytes())
    assert sha256(args.model.read_bytes()).hexdigest() == d["weights"]
    cfg = d["best"]
    a = Bank(args.part)
    b = Bank(args.part, True)
    result = changes(a, b, read(args.model, cfg["hidden"], True), cfg)
    print(result["old"], result["with_grouping"], result["with_detector"])
    (OUT / f"transfer-{args.part}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
