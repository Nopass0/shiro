"""Fit the probability of a recovered name and compare with literal ASR.

Negative and positive cases in a pair use identical speech. In an absent
trial we replace only the expected heading, leaving near-misses visible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench.names_data import VOICES, plan
from bench.span_calibrate import fit
from shira.named_speech import FILE, NUMBERS, choice, spoken, transcript


@dataclass(frozen=True)
class Case:
    x: np.ndarray | None
    direct: bool
    present: bool
    correct: bool
    key: str


def questions(data):
    name = data["exemplar"]
    other = data["rival"]
    target = data["target"]
    number = NUMBERS.index(target.split()[1]) if " " in target else 0
    suffix = f" {number}" if number else ""
    wanted = name + suffix
    wrong = name + (" 2" if not number else "")
    group = [wrong, other + suffix]
    return wanted, [wanted, *group], group


def items(src, split, partial=False):
    result = []
    for speaker in VOICES[split]:
        card = src / split / (speaker + ".json")
        if not partial and not card.exists():
            raise ValueError("run bench.names_data for " + speaker)
        hashes = []
        for i, meta in enumerate(plan(split, speaker)):
            path = src / split / f"{speaker}-{i:04d}.npz"
            if not path.is_file():
                continue
            hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
            with np.load(path, allow_pickle=False) as f:
                assert json.loads(str(f["metadata"])) == meta
                q = str(f["transcript"])
                trace = f["scores"].astype(np.float32)
            wanted, yes, no = questions(meta)
            for exist, options in ((True, yes), (False, no)):
                h = choice(q, options, trace) if transcript(trace) == q else None
                result.append(
                    Case(
                        h.x if h and not h.direct else None,
                        bool(h and h.direct),
                        exist,
                        bool(h and spoken(options[h.index]) == spoken(wanted)),
                        f"{speaker}-{i}",
                    )
                )
        if not partial:
            info = json.loads(card.read_text())
            if (
                len(hashes) != info["examples"]
                or info["order"] != hashlib.sha256("".join(hashes).encode()).hexdigest()
            ):
                raise ValueError("changed score matrix")
    return result


def summarize(rows, beta, cut, heuristic=False):
    n = sum(c.present for c in rows)
    accepted = [
        c
        for c in rows
        if c.direct
        or (c.x is not None and (heuristic or float(c.x @ beta[:-1] + beta[-1]) >= cut))
    ]
    good = sum(c.correct for c in accepted)
    false = sum(not c.present for c in accepted)
    return {
        "utterances": n,
        "exact": good,
        "wrong": len(accepted) - good - false,
        "absent_hit": false,
        "precision": round(good / max(1, len(accepted)), 4),
        "recall": round(good / max(1, n), 4),
    }


def trials(data, beta, cut):
    return {
        "literal": summarize(data, beta, 1e9),
        "ctc": summarize(data, beta, 0, True),
        "adjusted": summarize(data, beta, cut),
    }


def train(args):
    train = items(args.src, "train", args.partial)
    dev = items(args.src, "dev", args.partial)
    fit_rows = [r for r in train if r.x is not None]
    x = np.asarray([r.x for r in fit_rows], np.float64)
    y = np.asarray([r.correct for r in fit_rows], np.float64)
    print("recoverable candidates", x.shape, "labels", y.sum(), flush=True)
    beta = fit(x, y, 4.0)
    # Choose an operating point on development only. Require a margin
    # above chance and penalize wrong names much more than abstentions.
    grid = np.arange(0.25, 5.5, 0.25)

    def loss(t):
        v = summarize(dev, beta, t)
        return v["exact"] - 10 * (v["wrong"] + v["absent_hit"]), t

    cut = max(grid, key=loss) if len(dev) else 1.0
    meta = {
        "train": trials(train, beta, cut),
        "dev": trials(dev, beta, cut),
        "cut": cut,
        "positive": int(y.sum()),
        "negative": int(len(y) - y.sum()),
    }
    print(meta, flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out / FILE, beta=beta, cut=cut)
    meta["sha256"] = hashlib.sha256((args.out / FILE).read_bytes()).hexdigest()
    meta["partial"] = args.partial
    (args.out / "training.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf8"
    )
    for c in dev:
        if (
            c.x is not None
            and not c.direct
            and not c.correct
            and float(c.x @ beta[:-1] + beta[-1]) > 0
        ):
            print(c.key, round(float(c.x @ beta[:-1] + beta[-1]), 3), flush=True)


def test(args):
    meta = json.loads((args.out / "training.json").read_text(encoding="utf8"))
    if (
        meta["partial"]
        or args.partial
        or hashlib.sha256((args.out / FILE).read_bytes()).hexdigest() != meta["sha256"]
    ):
        raise ValueError("freeze weights first")
    with np.load(args.out / FILE, allow_pickle=False) as weights:
        data = items(args.src, "held")
        out = trials(data, weights["beta"], weights["cut"].item())
    with (args.out / "test.json").open("x", encoding="utf8") as f:
        json.dump({"sha256": meta["sha256"], "test": out}, f, indent=2)
        f.write("\n")
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--held", action="store_true")
    args = p.parse_args()
    (test if args.held else train)(args)
