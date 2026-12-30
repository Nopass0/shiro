"""Locally sample public OS-Atlas Windows rows by ZIP byte ranges.

The central directory, private PNGs and task names stay outside Git. The
reported selection fingerprint covers the ordered split, without identifiers.
No labels from the archive reach a reader except the requested text.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import zlib
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.atlas_stream import IMAGE, VOLUME, fetch, records
from scripts.get_data import CORPORA, digest
from scripts.target_dataset import day
from shira.window_row import ROW

DIRECTORY_BYTES = 16_280_422 + 98
DIRECTORY_SHA = "c9ba3d7ee7aacc1f2612f6789e1f30587e70aeb7c878f73e6e06117a484cbf70"
COUNT = {"dev": 72, "test": 128}
PATTERNS = (
    (
        "number",
        re.compile(
            "(?=[A-Za-z0-9 -]*[0-9]{2,})(?=[A-Za-z0-9 -]*[A-Za-z]{3,})[A-Za-z0-9 -]{5,34}"
        ),
    ),
    ("two", re.compile("[A-Za-z]{2,12} [A-Za-z]{2,13}")),
    ("word", re.compile("[A-Za-z]{4,14}")),
)


def key(value):
    return sha256(value.encode("ascii")).hexdigest()


def book(root, download):
    path = root / "central"
    if not path.exists() and download:
        data = fetch((3, VOLUME[3] - DIRECTORY_BYTES, DIRECTORY_BYTES))
        if sha256(data).hexdigest() != DIRECTORY_SHA:
            raise ValueError("Unexpected ZIP central directory")
        with path.open("xb") as f:
            f.write(data)
    data = path.read_bytes()
    if len(data) != DIRECTORY_BYTES or sha256(data).hexdigest() != DIRECTORY_SHA:
        raise ValueError("Corrupt central directory")
    pos = 0
    for _ in range(167488):
        sig, _, _, flag, method, _, _, crc, size, plain, n, x, c, disc, _, _, off = (
            struct.unpack_from("<4s6H3I5H2I", data, pos)
        )
        name = data[pos + 46 : pos + 46 + n]
        if (
            sig != b"PK\x01\x02"
            or disc
            or flag
            or method
            or size != plain
            or not IMAGE.fullmatch(name)
        ):
            raise ValueError("Malformed ZIP entry")
        if off == 2**32 - 1:
            kind, length, off = struct.unpack_from("<HHQ", data, pos + 46 + n)
            if x != 12 or kind != 1 or length != 8:
                raise ValueError("Malformed ZIP64 entry")
        if not 0 <= off < sum(VOLUME) or not 400 < size <= 16_000_000:
            raise ValueError("Unexpected ZIP size")
        pos += 46 + n + x + c
        yield name.decode("ascii"), (off, size, crc)
    if pos != len(data) - 98:
        raise ValueError("Unexpected ZIP directory length")


def earlier_ranges():
    """Reproduce scripts.atlas_stream --windows 140 --mb 16, not image data."""
    starts = np.cumsum((0,) + VOLUME)
    rng = np.random.default_rng(71219)
    n = 16 * 2**20
    for i in range(140):
        v = i % 4
        start = int(starts[v]) + int(rng.integers(0, (VOLUME[v] - n) // 65536)) * 65536
        yield start, start + n


def metadata(root, split, download=False):
    import ijson

    index = Path("data/raw/windows.json")
    if not digest(index, CORPORA["windows"][-1]):
        raise ValueError("Expected pinned Windows annotations")
    prior = set()
    bounds = tuple(earlier_ranges())
    choice = {}
    excluded = set()
    for name, info in book(root, download):
        off, size, _ = info
        if any(a <= off and off + size + 30 + len(name) <= b for a, b in bounds):
            prior.add(name)
            excluded.add(info[1:])
        if day(name) != split:
            excluded.add(info[1:])
        else:
            if name in choice and choice[name][1:] != info[1:]:
                raise ValueError("Ambiguous versions of a Windows image")
            choice[name] = info
    if len(prior) != 4815:
        raise ValueError("Earlier data selection changed")
    known = set(prior)
    all_items = defaultdict(set)
    with index.open("rb") as file:
        for item in ijson.items(file, "item", use_float=True):
            name = item["img_filename"]
            if name not in choice or name in known:
                continue
            for entry in item["elements"]:
                text = entry["instruction"]
                if not isinstance(text, str):
                    continue
                if ROW.fullmatch(text.lower()):
                    # Exclude the earlier numbered-control benchmark, too.
                    known.add(name)
                    excluded.add(choice[name][1:])
                    break
                all_items[name].add((text, tuple(entry["bbox"])))
    # Exact copies may occur under several names or session dates. Keep a
    # single task set per (size, CRC), excluding all known copies at once.
    groups = defaultdict(set)
    representatives = {}
    for k in sorted(all_items):
        group = choice[k][1:]
        if k not in known and group not in excluded:
            representatives.setdefault(group, k)
            groups[group].update(all_items[k])
    return {
        name: (choice[name], sorted(groups[group]))
        for group, name in representatives.items()
    }


def candidates(items):
    lines = []
    group = defaultdict(list)
    for text, box in items:
        q = text.lower()
        x, y, r, b = box
        if not (0 <= x < r <= 1 and 0 <= y < b <= 1):
            continue
        group[q].append(box)
        if not (
            0.005 < b - y < 0.060 and 0.015 < r - x < 0.37 and r - x > 1.7 * (b - y)
        ):
            continue
        for kind, pattern in PATTERNS:
            if pattern.fullmatch(text):
                lines.append((q, box, kind))
                break
    seen = set()
    for q, (x, y, r, b), kind in lines:
        if q in seen:
            continue
        seen.add(q)
        neighbors = {
            s
            for s, (l, t, _, z), _ in lines
            if s != q
            and abs(x - l) < 0.015
            and 0.9 * (b - y) < abs(y - t) < 0.26
            and 0.60 < (z - t) / (b - y) < 1.75
        }
        if not neighbors:
            continue
        rectangles = group[q]
        left, top = np.max(np.asarray(rectangles)[:, :2], axis=0)
        right, bottom = np.min(np.asarray(rectangles)[:, 2:], axis=0)
        area = None if (left >= right or top >= bottom) else (left, top, right, bottom)
        yield q, area, kind, len(neighbors)


def choose(root, split, download=False):
    pool = []
    for name, (info, items) in metadata(root, split, download).items():
        tasks = list(candidates(items))
        if not any(bounds for _, bounds, _, _ in tasks):
            continue
        priority = (
            0
            if any(t[2] == "number" for t in tasks)
            else 4 - min(max(t[3] for t in tasks), 3)
        )
        pool.append((priority, key("shiro-rows-v1-" + name), name, info, tasks, items))
    pool.sort()
    return [
        (name, info, tasks, items)
        for _, _, name, info, tasks, items in pool[: COUNT[split]]
    ]


def stats(plans):
    all_tasks = [t for _, _, tasks, _ in plans for t in tasks]
    positive = [t for t in all_tasks if t[1]]
    return {
        "frames": len(plans),
        "bytes": sum(info[1] for _, info, _, _ in plans),
        "targets": len(positive),
        "unique_labels": len({t[0] for t in positive}),
        "ambiguous": len(all_tasks) - len(positive),
        "types": dict(Counter(t[2] for t in positive)),
        "selection": key(
            json.dumps([(name, tasks) for name, _, tasks, _ in plans], sort_keys=True)
        ),
    }


def image_file(root, split, name):
    return root / split / (key(name) + ".png")


def image_bytes(root, split, name, info, download=False):
    off, size, crc = info
    path = image_file(root, split, name)
    if path.exists():
        data = path.read_bytes()
    elif download:
        for v, n in enumerate(VOLUME):
            if off < n:
                break
            off -= n
        wanted = 30 + len(name) + size
        if off + wanted > n:
            raise ValueError("Cross-volume image")
        raw = fetch((v, off, wanted))
        pair = next(records(raw), None)
        if not pair or pair[0] != name:
            raise ValueError("Unexpected image")
        _, data = pair
    else:
        raise ValueError("Missing private image")
    if len(data) != size or zlib.crc32(data) != crc:
        raise ValueError("Invalid image checksum")
    if not path.exists():
        with path.open("xb") as file:
            file.write(data)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=COUNT)
    p.add_argument("root", type=Path)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    if root.is_relative_to(Path.cwd().resolve()):
        p.error("Keep private cache outside your repository")
    (root / args.split).mkdir(mode=0o700, parents=True, exist_ok=True)
    plans = choose(root, args.split, args.download)
    summary = stats(plans)
    print(summary, flush=True)
    if not args.download:
        return
    if summary["bytes"] > 170 * 2**20:
        raise ValueError("Private image budget")
    for i, (name, info, _, _) in enumerate(plans, 1):
        try:
            image_bytes(root, args.split, name, info, True)
        except (ValueError, OSError, RuntimeError, zlib.error) as e:
            raise RuntimeError(f"Image {i} failed: {type(e).__name__}") from None
        if i % 12 == 0 or i == len(plans):
            print("verified", i, flush=True)


if __name__ == "__main__":
    main()
