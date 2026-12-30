"""Inspect development data, including full one-at-a-time q7 inference."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from bench.recollect_train import BASE, sets
from shira.fact_turn import allowed, check
from shira.recollect import Reader


def samples(work):
    args = SimpleNamespace(**json.loads((work / "training.json").read_text())["args"])
    return [x[2] for x in sets(args)[-1]]


def evaluate(work, rows, cut=2.0):
    reader = Reader(BASE, work)
    counts = Counter()
    bad = []
    for line, kind, mode, entity, value in rows:
        ans = reader.read(line)
        label = ans and (ans.kind, ans.mode, ans.subject, ans.value)
        exact = label == (kind, mode, entity, value)
        if kind != "none":
            counts["n"] += 1
            counts["full"] += int(bool(exact))
            counts["eligible"] += int(allowed(line))
        else:
            counts["distractor"] += 1
            counts["false"] += int(
                ans is not None and ans.mode != "other" and ans.kind != "none"
            )
        got = check(line, ans, cut)
        if got:
            counts[
                "precision_"
                + ("correct" if exact else ("false" if kind == "none" else "error"))
            ] += 1
            if not exact:
                bad.append(
                    [
                        line,
                        (kind, mode, entity, value),
                        label,
                        [
                            round(i, 1)
                            for i in (
                                ans.kind_gap,
                                ans.mode_gap,
                                ans.subject_gap,
                                ans.value_gap,
                            )
                        ],
                    ]
                )
        if kind != "none" and ans and not got and exact:
            counts["drop"] += 1
    print(work, counts, flush=True)
    (work / "dev.json").write_text(
        json.dumps({"counts": counts, "errors": bad}, ensure_ascii=False, indent=2)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work", nargs="+", type=Path)
    p.add_argument("--cut", type=float, default=2.0)
    args = p.parse_args()
    items = samples(args.work[0])
    for work in args.work:
        evaluate(work, items, args.cut)


if __name__ == "__main__":
    main()
