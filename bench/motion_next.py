"""Choose unseen publisher test episodes, before decoding or training on any frames.

Request only the TAR headers for skipped metadata. Check both the publisher
split and the actual TAR member name. Nonsequential and short shards are
reported explicitly. This traversal is not a random sample of all players.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import tarfile
from pathlib import Path

from scripts.vpt_stream import piece, scan, source, split

MANIFESTS = ("vpt_manifest", "vpt_expanded", "vpt_expanded_test")


def candidates(previous, folds, depth):
    if not 1 <= depth <= 12:
        raise ValueError("invalid scan length")
    known = {r["episode"] for r in previous}
    picked = set()
    for r in sorted(previous, key=lambda x: (x["group"], x["shard"])):
        number = int(r["episode"].split("/")[1])
        for step in range(1, depth + 1):
            name = f"{r['group']}/{number + step:05d}"
            if name in known or name in picked or name not in folds:
                break
            if folds[name] == "test":
                picked.add(name)
                yield r, name, step
                break


def padded(n):
    return (n + 511) // 512 * 512


def offset(row):
    pos = padded(row["start"] + row["bytes"])
    src = source(row["group"], row["shard"])
    data = piece(src, pos, 16 * 1024)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as arc:
        for key in ("info.json", "raw_metadata.jsonl.gz"):
            entry = arc.next()
            if (
                not entry
                or not entry.isfile()
                or entry.name != row["episode"] + "/" + key
            ):
                raise ValueError("unexpected metadata")
        if not 0 < entry.size < 250_000_000:
            raise ValueError("metadata too large")
        return pos + entry.offset_data + padded(entry.size)


def visit(job, folds):
    row, goal, steps = job
    for _ in range(steps):
        start = offset(row)
        row, _ = scan(row["group"], row["shard"], folds, start)
    if row["episode"] != goal or row["fold"] != "test" or not 1 < row["count"] <= 20000:
        raise ValueError("nonsequential archive")
    return {**row, "part": "test"}


def draw(output, depth, jobs, *, skip_followup=False):
    folds = split()
    prev = [
        row
        for k in (MANIFESTS + (("vpt_followup",) if skip_followup else ()))
        for row in json.loads(Path("data", k + ".json").read_bytes())
    ]
    chosen = list(candidates(prev, folds, depth))
    out, miss = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(visit, j, folds) for j in chosen]
        for (_, goal, _), future in zip(chosen, tasks, strict=True):
            try:
                row = future.result()
            except (tarfile.TarError, ValueError, RuntimeError, KeyError) as exc:
                print("omitted", goal, type(exc).__name__, str(exc)[:78])
                miss.append(goal)
                continue
            out.append(row)
            print(len(out), goal, row["count"], row["bytes"], flush=True)
    if len(out) < 5 or len({r["actions_sha256"] for r in out + prev}) != len(
        out + prev
    ):
        raise ValueError("incomplete or repeated samples")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        f.write(json.dumps(out, indent=2) + "\n")
    print(
        "planned",
        len(chosen),
        "sampled",
        len(out),
        "excluded",
        miss,
        "frames",
        sum(r["count"] for r in out),
        "bytes",
        sum(r["bytes"] for r in out),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--jobs", type=int, default=3, choices=range(1, 5))
    p.add_argument("--skip-followup", action="store_true")
    draw(**vars(p.parse_args()))
