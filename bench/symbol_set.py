"""Window controls in independent OS-Atlas PNGs. Caches remain private.

Use a split by calendar day, exclude the prior numbered-control, icon,
OCR and row samples, including exact copies from other sessions. Restrict
requests to a fixed public vocabulary, never arbitrary text on screens.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from bench.window_archive_set import (
    COUNT,
    VOLUME,
    candidates,
    image_bytes,
    key,
    metadata,
)
from shira.glyph_vocab import UI_NAMES
from shira.language import clean

RANGES = "096ec596c377c6b73904471980d0afe9b867b004cbebcf7b4da1b9c10bea8e51"
LIMIT = {"train": 440, "dev": 112, "test": 208}
VERSION = "miniature-2"


def seen_windows():
    data = Path("data/atlas-icon-ranges.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != RANGES:
        raise ValueError("Wrong OS-Atlas icon ranges")
    starts = np.cumsum((0,) + VOLUME)
    for v, off, size in json.loads(data):
        yield int(starts[v]) + off, int(starts[v]) + off + size


def topics(items):
    # This is an approximate, annotation-only proxy for compact buttons.
    # No claim that all targets are pictograms or even currently visible.
    words = defaultdict(set)
    for text, box in items:
        q = clean(re.sub(r"\([^()]*\)$", "", text))
        if q in UI_NAMES and len(q) >= 2:
            words[q].add(box)
    for q in sorted(words):
        if len(words[q]) != 1:
            continue
        box = next(iter(words[q]))
        x, y, right, bottom = box
        w, h = right - x, bottom - y
        if (
            0 <= x < right <= 1
            and 0 <= y < bottom <= 1
            and 0.006 <= w <= 0.053
            and 0.011 <= h <= 0.081
            and 0.28 < w / h < 1.04
        ):
            yield q, list(box)


def previous_rows(src, split):
    if split not in COUNT:
        return set()
    pool = []
    for name, (_, items) in src.items():
        tasks = list(candidates(items))
        if any(t[1] for t in tasks):
            priority = (
                0
                if any(t[2] == "number" for t in tasks)
                else 4 - min(max(t[3] for t in tasks), 3)
            )
            pool.append((priority, key("shiro-rows-v1-" + name), name))
    return {n for _, _, n in sorted(pool)[: COUNT[split]]}


def select(root, split, download):
    data = metadata(root, split, download)
    old = previous_rows(data, split)
    spans = list(seen_windows())
    # Exclude *all* names and byte-identical copies from previous icon data.
    from bench.window_archive_set import book

    prior = set()
    for name, (off, size, crc) in book(root, False):
        if any(off < hi and off + size + 30 + len(name) > lo for lo, hi in spans):
            prior.add((size, crc))
    pool = []
    freq = Counter()
    for name, (info, items) in data.items():
        if name in old or info[1:] in prior:
            continue
        tasks = list(topics(items))
        if len(tasks) >= 2:
            freq.update(q for q, _ in tasks)
            pool.append((name, info, tasks))

    # Use round-robin over the rarest label on each screen. Limit close
    # sequences of screenshots by keeping only one per ten seconds.
    buckets = defaultdict(list)
    for name, info, tasks in sorted(pool, key=lambda z: key(VERSION + z[0])):
        anchor = min(tasks, key=lambda t: (freq[t[0]], t[0]))[0]
        buckets[anchor].append((name, info, tasks))
    result = []
    moments = set()
    counts = Counter()
    for i in range(max(map(len, buckets.values()), default=0)):
        for q in sorted(buckets):
            if len(buckets[q]) <= i:
                continue
            name, info, tasks = buckets[q][i]
            stamp = name[:14]
            if stamp in moments:
                continue
            moments.add(stamp)
            tasks.sort(key=lambda t: (counts[t[0]], key(VERSION + name + t[0])))
            result.append((name, info, tasks[:8]))
            counts.update(t[0] for t in tasks[:8])
            if len(result) == LIMIT[split]:
                return result
    return result


def summary(plans):
    terms = Counter(q for _, _, tasks in plans for q, _ in tasks)
    return {
        "frames": len(plans),
        "requests": sum(terms.values()),
        "labels": len(terms),
        "max_count": max(terms.values(), default=0),
        "bytes": sum(info[1] for _, info, _ in plans),
        "digest": key(json.dumps(plans, sort_keys=True)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=LIMIT)
    p.add_argument("--download", action="store_true")
    p.add_argument("--images", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    if root.is_relative_to(Path.cwd().resolve()):
        p.error("Keep the private working folder outside the checkout")
    (root / args.split).mkdir(parents=True, exist_ok=True)
    items = select(root, args.split, args.download)
    stats = summary(items)
    print(stats, flush=True)
    if not items or stats["bytes"] > 400 * 2**20:
        raise ValueError("Empty subset or over budget")
    (root / (args.split + ".json")).write_text(json.dumps(items))
    if not args.images:
        return

    def fetch(plan):
        name, info, _ = plan
        image_bytes(root, args.split, name, info, download=args.download)
        return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, _ in enumerate(pool.map(fetch, items), 1):
            if n % 32 == 0 or n == len(items):
                print("verified images", n, flush=True)


if __name__ == "__main__":
    main()
