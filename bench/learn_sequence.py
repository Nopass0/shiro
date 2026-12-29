"""Induce a compact parameterized procedure from successful local lessons.

The resulting program contains typed slots and observed action transitions.
No images, coordinates, file contents, user commands or identifying strings
from a personal desktop are inputs to this exercise.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

from bench.office_web.teacher import Teacher


def slots(samples, pattern):
    found = {
        match.groups() for s in samples if (match := re.fullmatch(pattern, s.goal))
    }
    if len(found) != 1:
        raise ValueError("missing or ambiguous demonstration slots")
    return found.pop()


def extract(samples):
    """Keep the majority direct-click route. Collapse a repeated scroll into
    a conditional transition and infer slots from actual values in the log.
    """
    if any(s.action == "key" for s in samples):
        return None
    types = [step.value for step in samples if step.action == "type"]
    if len(types) != 6 or types[0] != types[1]:
        raise ValueError("need a project, query, heading, leader, amount and reply")
    who, stamp = slots(samples, r"Открой согласованное .*?«([^»]+)» за (.+)\.")
    (group,) = slots(samples, r"Укажи группировку «([^»]+)»\.")
    replacements = [
        (who, "sender"),
        (stamp, "stamp"),
        (group, "group"),
        (types[0], "project"),
    ]
    typed = iter(["project", "project", "heading", "leader", "amount", "answer"])
    previous = None
    ops = []
    for s in samples:
        goal = s.goal
        for example, key in replacements:
            goal = goal.replace(example, "{" + key + "}")
        if s.action == "scroll":
            if "сводную таблицу" in goal.lower():
                continue
            if previous == goal:
                continue
        previous = goal
        if s.action == "type":
            goal = next(typed)
        ops.append((s.action, goal))
    return tuple(ops)


def induce(paths):
    paths = tuple(Path(p).resolve() for p in paths)
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate demonstration")
    if len(
        {hashlib.sha256((p / "steps.jsonl").read_bytes()).digest() for p in paths}
    ) != len(paths):
        raise ValueError("duplicate demonstration log")
    valid = [path for folder in paths if (path := extract(list(Teacher(folder))))]
    if not valid:
        raise ValueError("need at least two direct-click demonstrations")
    winners = collections.Counter(valid)
    route, n = winners.most_common(1)[0]
    if n < 2 or n * 2 <= len(valid):
        raise ValueError("ambiguous sequence")
    return {
        "version": 1,
        "rollouts": len(paths),
        "direct": len(valid),
        "support": n,
        "ops": route,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("data/sight_route.json"))
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(induce(a.paths), ensure_ascii=False, indent=2) + "\n", "utf8"
    )
