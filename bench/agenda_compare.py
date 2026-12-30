"""Compare timestamp revisions on a new generated set, including whole rows."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from bench.agenda_examples import annotated, stamps
from shira.agenda import Head, profiles


def evaluate(source, weights):
    heads = {k: Head(path, "clock") for k, path in weights.items()}
    groups = {name: Counter() for name in [*heads, "first", "last"]}
    for text, topic, expect in source:
        times, x = zip(*profiles(text, topic))
        rich_x = None
        values = [m[0] for m in times]
        sel = {"first": values[0], "last": values[-1]}
        for key, head in heads.items():
            if head.rich and rich_x is None:
                _, rich_x = zip(*profiles(text, topic, rich=True))
            p = head.probabilities(np.array(rich_x if head.rich else x, "f"))[:, 1]
            idx = np.argsort(-p)
            sel[key] = (
                values[idx[0]]
                if p[idx[0]] >= 0.86 and (len(idx) < 2 or p[idx[1]] < 0.42)
                else None
            )
        for name, choice in sel.items():
            k = (
                "correct"
                if choice and choice == expect
                else "miss"
                if choice is None and expect
                else "blocked"
                if choice is None
                else "spurious"
                if expect is None
                else "wrong"
            )
            groups[name][k] += 1
    return groups


def main():
    p = argparse.ArgumentParser()
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    heads = {
        name + "-" + method: folder / ("clock-" + method + ".npz")
        for folder, name in [(args.before, "first"), (args.after, "more")]
        for method in ("adam", "row")
    }
    samples = {
        "templates": stamps(3500, 950832, True),
        "notes": annotated(3500, 950833),
    }
    output = {k: evaluate(v, heads) for k, v in samples.items()}
    print(output, flush=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
