"""Сверка кода Rust с исходными парадигмами для всех разделов словаря."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

from bench.office_declension import INPUT, read


def index(groups, rows):
    classes = [dict(g) for g in groups]
    roots = defaultdict(list)
    for s, k in rows:
        roots[s].append(classes[k])
    return roots


def lookup(roots, x, y):
    a = b = 0
    for end in range(max(3, max(len(x), len(y)) - 8), min(20, len(x), len(y)) + 1):
        if x[:end] != y[:end]:
            break
        for values in roots.get(x[:end], ()):
            u, v = values.get(x[end:], 0), values.get(y[end:], 0)
            if u and v:
                a |= u
                b |= v
    return a, b


def challenges(groups, rows):
    rng = random.Random(900191)
    for i, (s, k) in enumerate(rows):
        group = groups[k]
        x, y = rng.sample(group, 2)
        a, b = s + x[0], s + y[0]
        yield "same", a, b
        if i % 4 == 0:
            yield "reverse", b, a
        if i % 4 == 1:
            t, z = rows[(i + 1) % len(rows)]
            yield "neighbor", a, t + rng.choice(groups[z])[0]
        if i % 4 == 2:
            yield "ending", a, s + rng.choice(rng.choice(groups))[0]
        if i % 4 == 3:
            yield "truncated", a, b[: rng.randrange(1, len(b))]


def test(binary, dictionary):
    groups, rows = read(dictionary)
    roots = index(groups, rows)
    examples = list(challenges(groups, rows))
    ref = [lookup(roots, x, y) for _, x, y in examples]
    inp = "".join(f"{a}\t{b}\n" for _, a, b in examples).encode()
    start = time.perf_counter_ns()
    result = subprocess.run(
        [str(binary.resolve(strict=True))],
        input=inp,
        capture_output=True,
        check=True,
        timeout=90,
    )
    ms = (time.perf_counter_ns() - start) / 1e6
    got = [tuple(map(int, row.split())) for row in result.stdout.splitlines()]
    mismatch = Counter()
    sets = defaultdict(Counter)
    for (name, _, _), a, b in zip(examples, ref, got, strict=True):
        sets[name]["examples"] += 1
        sets[name]["related"] += int(a != (0, 0))
        if a != b:
            mismatch[name] += 1
    if mismatch:
        raise ValueError(f"Различия {mismatch}")
    blob = Path("models/office-declension.bin").read_bytes()
    return {
        "source_sha256": INPUT,
        "sha256": hashlib.sha256(blob).hexdigest(),
        "pairs": len(got),
        "different": sum(mismatch.values()),
        "sets": sets,
        "wall_with_io_ms": round(ms, 2),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("source", type=Path)
    spec = p.parse_args()
    print(json.dumps(test(spec.binary, spec.source), indent=2))
