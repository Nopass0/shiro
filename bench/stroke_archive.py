"""A second Windows evaluation, excluding previous sampled pages and time bursts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench.symbol_cache import plans
from bench.symbol_set import previous_rows, seen_windows, summary, topics
from bench.window_archive_set import book, image_bytes, key, metadata

SEED = "new-toolbar-8"
MAX = 156


def seconds(filename):
    return int(filename[9:11]) * 3600 + int(filename[11:13]) * 60 + int(filename[13:15])


def choose(root):
    data = metadata(root, "test", False)
    old = previous_rows(data, "test")
    known = plans(root, "test")
    dates = {name[:8] for name, _, _ in known}
    if dates != {"20240827"}:
        raise ValueError("Expected original day")
    times = [seconds(name) for name, _, _ in known]
    excluded = {
        tuple(info[1:])
        for s in ("train", "dev", "test")
        for _, info, _ in plans(root, s)
    }
    excluded.update(data[n][0][1:] for n in old)
    spans = list(seen_windows())
    for name, (off, size, crc) in book(root, False):
        if any(off < hi and off + size + 30 + len(name) > lo for lo, hi in spans):
            excluded.add((size, crc))
    options = []
    for name, (info, items) in data.items():
        if info[1:] in excluded:
            continue
        qs = list(topics(items))
        if len(qs) < 2:
            continue
        separation = min(abs(seconds(name) - t) for t in times)
        options.append((separation, name, info, qs))
    print(
        "Eligible pages by minimum distance in seconds",
        [(s, sum(r[0] >= s for r in options)) for s in (1, 3, 5, 10, 20, 60, 120)],
        flush=True,
    )
    options.sort(key=lambda r: key(SEED + r[1]))
    selected = []
    labels = Counter()
    bytime = set()
    for threshold in (120, 60, 20, 10, 5, 3):
        for dt, name, info, qs in options:
            if dt < threshold or name[:14] in bytime:
                continue
            bytime.add(name[:14])
            qs = sorted(qs, key=lambda q: (labels[q[0]], key(SEED + name + q[0])))[:8]
            labels.update(n for n, _ in qs)
            selected.append((name, info, qs))
            if len(selected) == MAX:
                break
        if len(selected) == MAX:
            break
    print(
        "Minimum distance",
        min((abs(seconds(n) - t) for n, _, _ in selected for t in times), default=None),
        flush=True,
    )
    return selected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--images", action="store_true")
    a = p.parse_args()
    if a.root.resolve().is_relative_to(Path.cwd().resolve()):
        p.error("Keep images outside the project")
    chosen = choose(a.root)
    counts = summary(chosen)
    print(counts, flush=True)
    if counts["bytes"] > 255 * 2**20:
        p.error("Archive budget exceeded")
    dst = a.root / "fresh.json"
    dst.write_text(json.dumps(chosen))
    if chosen and a.images:
        (a.root / "fresh").mkdir(exist_ok=True)

        def fetch(row):
            image_bytes(a.root, "fresh", *row[:2], download=True)
            return 1

        with ThreadPoolExecutor(max_workers=4) as pool:
            print("Verified", sum(pool.map(fetch, chosen)), flush=True)
