"""Mask a pair of grounded chat measurements while preserving full scenes."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from bench.conversation import blind, save, sha
from bench.conversation_pairs import read


def prepare(before, after, directory):
    a, b = read(before), read(after)
    for k in ["cases", "model", "draft", "threads", "passes", "turn_spacing_s"]:
        if a[k] != b[k]:
            raise ValueError(f"Mismatched {k}")
    for k in [
        "router",
        "goals",
        "episodes",
        "affect",
        "memory",
        "llama",
        "draft",
        "dialogue",
    ]:
        if a["sources"][k] != b["sources"][k]:
            raise ValueError(f"Mismatched {k}")
    # These measurements intentionally compare two versions of talk.
    for obj in [a, b]:
        obj.update(scenarios=obj["cases"], split="external")
    pairs, key = blind(a, b, random.SystemRandom().getrandbits(64))
    directory.mkdir(exist_ok=False)
    save(directory / "pairs.json", pairs)
    save(
        directory / "marks.json",
        {
            scene: [None if t["command"] else [None, None] for t in turns]
            for scene, turns in pairs.items()
        },
    )
    save(
        directory / "order.json",
        {
            "left": sha(before),
            "right": sha(after),
            "pairs": sha(directory / "pairs.json"),
            "swapped": key,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("directory", type=Path)
    a = p.parse_args()
    prepare(a.before, a.after, a.directory)


if __name__ == "__main__":
    main()
