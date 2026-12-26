"""Shuffle complete conversations for paired review and score after unmasking."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from bench.conversation import blind, save, sha


def read(path):
    return json.loads(path.read_text("utf-8"))


def prepare(before, after, folder):
    a, b = read(before), read(after)
    for key in (
        "model_sha",
        "draft",
        "threads",
        "worker",
        "passes",
        "scenarios",
        "split",
    ):
        if a[key] != b[key]:
            raise ValueError(f"Different {key}")
    pairs, order = blind(a, b, random.SystemRandom().getrandbits(64))
    folder.mkdir(exist_ok=False)
    forms = {}
    for scene, turns in pairs.items():
        forms[scene] = []
        for r in turns:
            forms[scene].append(None if r["command"] else [None, None])
    save(folder / "pairs.json", pairs)
    save(folder / "marks.json", forms)
    save(
        folder / "order.json",
        {
            "left": sha(before),
            "right": sha(after),
            "pairs": sha(folder / "pairs.json"),
            "swapped": order,
        },
    )


def score(folder):
    key = read(folder / "order.json")
    pairs = read(folder / "pairs.json")
    marks = read(folder / "marks.json")
    if (
        key["pairs"] != sha(folder / "pairs.json")
        or pairs.keys() != marks.keys()
        or pairs.keys() != key["swapped"].keys()
    ):
        raise ValueError("Review or key does not match the transcript")
    counts = [[0] * 3 for _ in range(3)]
    scenes = {}
    for scene, turns in pairs.items():
        ab = [0, 0]
        for turn, val in zip(turns, marks[scene], strict=True):
            if turn["command"]:
                if val is not None:
                    raise ValueError("Commands are scored separately")
                continue
            if (
                not isinstance(val, list)
                or len(val) != 2
                or any(type(m) is not int or m not in (0, 1, 2) for m in val)
            ):
                raise ValueError(
                    f"Expected two ratings in 0..2 for {scene}: {turn['text']}"
                )
            x, y = val[::-1] if key["swapped"][scene] else val
            counts[x][y] += 1
            ab[0] += x
            ab[1] += y
        scenes[scene] = ab

    return {
        "before_sha": key["left"],
        "after_sha": key["right"],
        "rows_before_columns_after": counts,
        "turns": sum(map(sum, counts)),
        "after_better": sum(counts[i][j] for i in range(3) for j in range(i + 1, 3)),
        "before_better": sum(counts[i][j] for i in range(3) for j in range(i)),
        "tied": sum(counts[i][i] for i in range(3)),
        "before_total": sum(x for x, y in scenes.values()),
        "after_total": sum(y for x, y in scenes.values()),
        "scenes_before_after": scenes,
        "marks_a_b": marks,
        "swapped": key["swapped"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(required=True, dest="job")
    p = jobs.add_parser("prepare")
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("folder", type=Path)
    p = jobs.add_parser("score")
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    a = parser.parse_args()
    if a.job == "prepare":
        prepare(a.before, a.after, a.folder)
    else:
        save(a.out, score(a.folder))


if __name__ == "__main__":
    main()
