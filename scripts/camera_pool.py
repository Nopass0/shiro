"""Build a disjoint photo pool by streaming Open Images boxes and attributions.

Only metadata for qualifying monitor/laptop photos is retained. Raw images
are not redistributed. Screen interiors must be annotated separately before use.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from scripts.open_puzzles import CC, ROOT

HOST = "https://storage.googleapis.com/openimages/2018_04/train/"
TABLES = {
    "train-annotations-bbox.csv": (1194033454, "3IkRUnWtbQx3G9ZZCqcaww=="),
    "train-images-boxable-with-rotation.csv": (638407721, "pKwLzttcLfTRsSMNxrQbjw=="),
}


def stream(name):
    """Range requests, in order. Never trust a partial/misdirected response."""
    total, md5 = TABLES[name]
    block = 1 << 24
    checksum = hashlib.md5(usedforsecurity=False)
    strong = hashlib.sha256()

    def fetch(index):
        start = index * block
        stop = min(total - 1, start + block - 1)
        for attempt in range(5):
            try:
                with requests.get(
                    HOST + name,
                    headers={"Range": f"bytes={start}-{stop}"},
                    timeout=(8, 90),
                    stream=True,
                ) as r:
                    if (
                        r.status_code != 206
                        or r.headers.get("Content-Range")
                        != f"bytes {start}-{stop}/{total}"
                    ):
                        raise OSError(f"unexpected metadata range {r.status_code}")
                    b = r.raw.read(block + 1)
                    if len(b) != stop - start + 1:
                        raise OSError("short block")
                    return b
            except (OSError, requests.RequestException):
                if attempt == 4:
                    raise

    tail = b""
    with ThreadPoolExecutor(3) as pool:
        n = (total + block - 1) // block
        inflight = {i: pool.submit(fetch, i) for i in range(min(n, 3))}
        for i in range(n):
            b = inflight.pop(i).result()
            if i + 3 < n:
                inflight[i + 3] = pool.submit(fetch, i + 3)
            checksum.update(b)
            strong.update(b)
            rows = tail + b
            pos = rows.rfind(b"\n") + 1
            tail = rows[pos:]
            yield from io.BytesIO(rows[:pos])
            if i % 10 == 0:
                print(name, i + 1, n, flush=True)
        if tail:
            yield tail
    if base64.b64encode(checksum.digest()).decode() != md5:
        raise ValueError("metadata checksum mismatch")
    print(name, strong.hexdigest(), flush=True)


def build(dest):
    labels = {
        k.encode(): v
        for k, v in csv.reader(
            (ROOT / "class-descriptions-boxable.csv").open(encoding="utf8")
        )
    }
    human = {
        k
        for k, v in labels.items()
        if v.startswith("Human ") or v in {"Person", "Man", "Woman", "Boy", "Girl"}
    }
    display = {
        k
        for k, v in labels.items()
        if v in {"Computer monitor", "Laptop", "Television"}
    }
    targets = defaultdict(list)
    hidden = False
    prev = None
    for line in stream("train-annotations-bbox.csv"):
        key = line[:16]
        if key != prev:
            prev = key
            hidden = False
        label = line.split(b",", 3)[2]
        if label in human:
            hidden = True
            targets.pop(key, None)
        if hidden or label not in display:
            continue
        values = line.rstrip().split(b",")
        if any(v != b"0" for v in values[9:12]):
            continue
        x, r, y, b = map(float, values[4:8])
        if r - x >= 0.42 and b - y >= 0.26:
            targets[key].append([labels[label], x, y, r, b])
    blocked = {
        r["url"].split("/")[4].casefold()
        for f in ("monitors", "camera_tune")
        for r in json.loads((ROOT / (f + ".json")).read_text("utf8"))
    }
    print("large screens", len(targets), flush=True)
    pool = {}

    def rows():
        for row in stream("train-images-boxable-with-rotation.csv"):
            yield row.decode("utf8")

    for row in csv.DictReader(rows()):
        key = row["ImageID"]
        if (
            key.encode() not in targets
            or row["License"] != CC
            or not re.fullmatch("[a-f0-9]{16}", key)
        ):
            continue
        link = row["OriginalLandingURL"]
        if not re.fullmatch(r"https://www\.flickr\.com/photos/[^/ ]+/\d+/?", link):
            continue
        if link.split("/")[4].casefold() in blocked:
            continue
        pool[key] = {
            "id": key,
            "author": " ".join(row["Author"].split())[:180],
            "url": link,
            "boxes": targets[key.encode()],
        }
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(json.dumps(pool, ensure_ascii=False, sort_keys=True), "utf8")
    print("independent CC BY 2.0", len(pool))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "camera_pool.json")
    build(p.parse_args().out)
