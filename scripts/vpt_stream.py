"""Stream pinned VPT demonstrations, with no installed game or recorder required.

Only the action labels and RGB are retained. Never extract a TAR to disk.
No pose, item, GUI state, held action, world seed or future frame enters a
model input. Use the publisher's world-based test split.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path("data/cache/vpt")
REV = "692256058b478411a09adba112d8d2ada1dc6227"
URL = f"https://huggingface.co/datasets/jxiong60/vpt-contractor/resolve/{REV}/"
SPLIT = "a5197a16f3c2b602d40e07a5fa82b9dd1c4a7d63d804028d14c77a16012c97d7"
SHARDS = {"c06": 141, "c07": 272, "c08": 75, "c09": 155, "c10": 43}
KEYS = ("forward", "back", "left", "right", "jump", "sprint", "sneak", "attack", "use")
WIDTH, HEIGHT = 64, 36
LOCAL = threading.local()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def piece(path, start, n):
    if not hasattr(LOCAL, "conn"):
        LOCAL.conn = requests.Session()
    if not (0 <= start < 6_000_000_000 and 0 < n <= 32 * 1024**2):
        raise ValueError("invalid range")
    for attempt in range(5):
        try:
            end = start + n - 1
            with LOCAL.conn.get(
                URL + path,
                headers={"Range": f"bytes={start}-{end}"},
                timeout=(10, 55),
                stream=True,
            ) as r:
                if r.status_code != 206 or not r.headers.get(
                    "content-range", ""
                ).startswith(f"bytes {start}-{end}/"):
                    raise ValueError(f"range {r.status_code}")
                raw = r.raw.read(n + 1)
                if len(raw) != n:
                    raise ValueError("short read")
                return raw
        except (ValueError, requests.RequestException, OSError) as err:
            if attempt == 4:
                raise RuntimeError(
                    f"could not read {path} at {start} ({type(err).__name__})"
                ) from None
            time.sleep(1.5**attempt)


def split():
    data = piece("split.csv", 0, 890094)
    if digest(data) != SPLIT:
        raise ValueError("split check")
    return {
        r["episode"]: r["split"] for r in csv.DictReader(io.StringIO(data.decode()))
    }


def source(group, shard):
    if not (group in SHARDS and type(shard) is int and 0 <= shard < SHARDS[group]):
        raise ValueError("shard number")
    return f"data/{group}/{group}-{shard:05d}.tar"


def scan(group, shard, folds, offset=0):
    path = source(group, shard)
    raw = piece(path, offset, 1536 * 1024)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as stream:
        episode = None
        labels = None
        for member in stream:
            if member.isdir():
                continue
            if not member.isfile() or not re.fullmatch(
                group + r"/\d+/(actions\.jsonl|events\.csv|frames\.mp4)", member.name
            ):
                raise ValueError("unknown member")
            folder, name = member.name.rsplit("/", 1)
            if episode is None:
                episode = folder
            if episode != folder:
                raise ValueError("different episode")
            if name == "actions.jsonl":
                if member.size > 2**21:
                    raise ValueError("actions too large")
                labels = stream.extractfile(member).read()
            elif name == "frames.mp4":
                if labels is None or not 4000 < member.size < 450_000_000:
                    raise ValueError("bad video")
                return {
                    "group": group,
                    "shard": shard,
                    "offset": offset,
                    "episode": episode,
                    "fold": folds[episode],
                    "count": len(labels.splitlines()),
                    "actions_sha256": digest(labels),
                    "bytes": member.size,
                    "start": member.offset_data + offset,
                }, labels
    raise ValueError("incomplete entries")


def inspect(args):
    folds = split()
    args.output.mkdir(parents=True, exist_ok=True)
    paths = [
        (g, int(i))
        for g in args.groups
        for i in np.random.default_rng(args.seed + int(g[1:])).permutation(SHARDS[g])[
            : args.n
        ]
    ]

    def visit(key):
        info, _ = scan(*key, folds)
        return info

    out = []
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as workers:
        for k, info in enumerate(workers.map(visit, paths), 1):
            out.append(info)
            if k % 12 == 0:
                print(k, sum(r["fold"] == "test" for r in out), flush=True)
            dst = args.output / "index.json"
            dst.write_text(json.dumps(out, indent=2) + "\n")
    print(
        len(out),
        "episodes",
        sum(r["count"] for r in out),
        "frames",
        sum(r["bytes"] for r in out),
        "bytes",
    )


def actions(labels):
    y = []
    pose = []
    for line in labels.splitlines():
        row = json.loads(line)
        p = row["pose"]
        pose.append((p["pitch"], p["yaw"]))
        y.append([*(int(row.get(k, 0)) for k in KEYS), *row.get("mouse", [0.0, 0.0])])
    a = np.asarray(y, dtype=np.float32)
    if (
        a.ndim != 2
        or a.shape[1] != len(KEYS) + 2
        or not np.isfinite(a).all()
        or not np.isin(a[:, : len(KEYS)], (0, 1)).all()
    ):
        raise ValueError("action vocabulary")
    # Audit only. The array with pose measurements never enters a learner.
    d = (np.diff(np.asarray(pose), axis=0) + 180) % 360 - 180
    hit = np.isclose((d - a[:-1, -2:] + 180) % 360 - 180, 0, atol=0.03)
    return a, hit.mean(axis=0).round(5).tolist()


def video(row, path):
    h = hashlib.sha256()
    size = row["bytes"]
    key = source(row["group"], row["shard"])
    with path.open("wb") as f:
        for pos in range(0, size, 16 * 1024**2):
            b = piece(key, row["start"] + pos, min(16 * 1024**2, size - pos))
            f.write(b)
            h.update(b)
    if "sha256" in row and h.hexdigest() != row["sha256"]:
        raise ValueError("revision or movie hash")
    return h.hexdigest()


def decode(path, total):
    # Contract for the tiny native reader. 64x36 limited-range luma and
    # 32x18 chroma. A single observation needs 3456 bytes.
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-i",
        str(path),
        "-an",
        "-filter_threads",
        "1",
        "-vf",
        f"scale={WIDTH}:{HEIGHT}:flags=area,format=yuv420p",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(total + 1),
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    data = subprocess.check_output(command)
    if len(data) != total * WIDTH * HEIGHT * 3 // 2:
        raise ValueError(f"frame count {len(data)} vs {total}")
    return np.frombuffer(data, np.uint8).reshape(total, -1)


def cache_path(root, episode):
    if not re.fullmatch(r"c(06|07|08|09|10)/[0-9]{5}", episode):
        raise ValueError("episode name")
    return root / (episode.replace("/", "-") + ".npz")


def load(root, manifest, jobs=2, limit=0):
    rows = json.loads(manifest.read_text("utf8"))
    folds = split()
    # Pull one episode from each version before advancing. Use a separate
    # fixed validation fold from training worlds and keep the test fold sealed.
    rows.sort(key=lambda x: x["episode"])
    diverse = []
    for g in SHARDS:
        for i, row in enumerate(
            [s for s in rows if s["group"] == g and s["fold"] == "train"]
        ):
            diverse.append((i, row))
            row["part"] = "dev" if i in (1, 14, 25, 35) else "train"
    rows = [r for _, r in sorted(diverse, key=lambda p: p[0])] + [
        r for r in rows if r["fold"] == "test"
    ]
    for row in rows:
        row.setdefault("part", "test")
    root.mkdir(parents=True, exist_ok=True)

    def one(row):
        name = row["episode"]
        path = cache_path(root, name)
        if path.is_file():
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(z["meta"].tobytes())
            if not all(meta.get(k) == v for k, v in row.items()):
                raise ValueError("cache mismatch")
            return meta
        audit, labels = scan(row["group"], row["shard"], folds, row["offset"])
        if any(row[k] != v for k, v in audit.items()):
            raise ValueError("source mismatch")
        y, exact = actions(labels)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            movie = Path(directory) / "video.mp4"
            checksum = video(row, movie)
            frame = decode(movie, len(y))
        meta = {**row, "sha256": checksum, "axis_agreement": exact}
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as file:
            np.savez(
                file,
                frames=frame,
                actions=y,
                meta=np.frombuffer(json.dumps(meta).encode(), "B"),
            )
        os.replace(tmp, path)
        return meta

    results = []
    failed = []
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        futures = {pool.submit(one, row): row for row in rows[: limit or len(rows)]}
        for f in concurrent.futures.as_completed(futures):
            try:
                info = f.result()
            except (
                ValueError,
                OSError,
                KeyError,
                RuntimeError,
                json.JSONDecodeError,
                tarfile.TarError,
                subprocess.SubprocessError,
                requests.RequestException,
            ) as err:
                r = futures[f]
                failed.append(r["episode"])
                print(
                    "missing",
                    r["episode"],
                    type(err).__name__,
                    str(err)[:130],
                    flush=True,
                )
                continue
            results.append(info)
            (root / "downloaded.json").write_text(
                json.dumps(sorted(results, key=lambda x: x["episode"]), indent=2) + "\n"
            )
            print(
                len(results),
                info["episode"],
                info["part"],
                info["count"],
                info["axis_agreement"],
                flush=True,
            )
    if failed:
        raise RuntimeError("incomplete set, rerun to resume from verified inputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument(
        "--groups", nargs="+", choices=SHARDS, default=["c07", "c10", "c08", "c09"]
    )
    p.add_argument("--seed", type=int, default=4812)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--load", type=Path)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    if a.load:
        load(a.output, a.load, a.jobs, a.limit)
    else:
        inspect(a)
