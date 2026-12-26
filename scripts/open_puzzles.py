"""Reproducible out-of-domain photo puzzles from Open Images validation.

All Open Images photographs selected here are credited CC BY 2.0.
This split is independent of the Flowers corpus and all random illustrations.
Raw photographs never go into a checkpoint or the repository.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("data/raw/open-images")
METADATA = {
    "validation.csv": (
        "2018_04/validation/validation-images-with-rotation.csv",
        "ed93a0e121fe345effdfc7359b848dbc64a1ff6778c8c73563157cb500b33a17",
    ),
    "validation-annotations-bbox.csv": (
        "2018_04/validation/validation-annotations-bbox.csv",
        "aebdfc1dbae39dc1f25d2079720f95c5963eeaf9ff23fe638522f09aeb306ee7",
    ),
    "class-descriptions-boxable.csv": (
        "v5/class-descriptions-boxable.csv",
        "2fa47fb1b87e71c90b9fbee2dc1184eb8c59601bb811ea4424b200653cedff8e",
    ),
}
IMAGES = "https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg"
CC = "https://creativecommons.org/licenses/by/2.0/"
TOPICS = (
    "Cat",
    "Lighthouse",
    "Airplane",
    "Bird",
    "Train",
    "Butterfly",
    "Boat",
    "Dog",
    "Tree",
    "Elephant",
    "Car",
    "Castle",
    "Fish",
    "Fruit",
    "Fountain",
    "Skyscraper",
    "Duck",
    "House",
    "Squirrel",
    "Flower",
    "Deer",
    "Motorcycle",
    "Mushroom",
    "Horse",
)
SPLITS = ("practice", "development", "test", "train")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def get(url, limit):
    with urllib.request.urlopen(url, timeout=18) as r:
        body = r.read(limit + 1)
    if len(body) > limit:
        raise ValueError("download too large")
    return body


def candidates(split):
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, (key, sha) in METADATA.items():
        path = ROOT / name
        if not path.exists():
            data = get("https://storage.googleapis.com/openimages/" + key, 32 << 20)
            if digest(data) != sha:
                raise ValueError("metadata changed")
            path.write_bytes(data)
        if digest(path.read_bytes()) != sha:
            raise ValueError("unexpected metadata")
    names = dict(
        csv.reader((ROOT / "class-descriptions-boxable.csv").open(encoding="utf-8"))
    )
    excluded = set()
    # Avoid a contributor overlap with the seam net's older training source.
    flowers = json.loads(
        Path("reports/drag_photo_credits.json").read_text(encoding="utf-8")
    )
    used = {
        x.split("/photos/")[1].split("/")[0].lower()
        for x in flowers["photo_credits"]["train"]
    }

    topics = defaultdict(set)
    with (ROOT / "validation-annotations-bbox.csv").open(encoding="utf-8") as f:
        for box in csv.DictReader(f):
            key = box["ImageID"]
            name = names.get(box["LabelName"], "")
            if name.startswith("Human ") or name in (
                "Person",
                "Man",
                "Woman",
                "Girl",
                "Boy",
            ):
                excluded.add(key)
            if name in TOPICS and box["IsDepiction"] == "0":
                topics[key].add(name)
    choices = defaultdict(list)
    with (ROOT / "validation.csv").open(encoding="utf-8") as f:
        for x in csv.DictReader(f):
            key = x["ImageID"]
            if (
                not re.fullmatch("[0-9a-f]{16}", key)
                or key not in topics
                or key in excluded
                or x["License"] != CC
            ):
                continue
            if not re.fullmatch(
                r"https://www\.flickr\.com/photos/[^/ ]+/\d+/?", x["OriginalLandingURL"]
            ):
                continue
            author_id = x["OriginalLandingURL"].split("/")[4].lower()
            if author_id in used:
                continue
            # Each Open Images author contributes to only one split.
            bucket = int(digest(author_id.encode("utf-8"))[:2], 16) % 10
            if (
                (bucket in {0, 1, 2, 3, 4} and split != "train")
                or (bucket == 5 and split != "practice")
                or (bucket in (6, 8) and split != "development")
                or (bucket in (7, 9) and split != "test")
            ):
                continue

            name = min(topics[key], key=lambda t: digest((t + key).encode()))
            choices[name].append(
                {
                    "id": key,
                    "topic": name,
                    "author": " ".join(x["Author"].split())[:180],
                    "url": x["OriginalLandingURL"],
                    "license": CC,
                }
            )
    for r in choices.values():
        r.sort(key=lambda x: digest(("shiro 2026a" + x["id"]).encode()))
    seen = set()
    for k in range(max(map(len, choices.values()))):
        for name in TOPICS:
            if len(choices[name]) <= k:
                continue
            row = choices[name][k]
            url = row["url"]
            a = url.split("/")[4].lower()
            if a in seen:
                continue
            seen.add(a)
            yield row


def acquire(row):
    path = ROOT / (row["id"] + ".jpg")
    try:
        data = (
            path.read_bytes()
            if path.exists()
            else get(IMAGES.format(row["id"]), 6 << 20)
        )
        if not data.startswith(b"\xff\xd8\xff"):
            return None
        im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if im is None or min(im.shape[:2]) < 205:
            return None
        if not path.exists():
            path.write_bytes(data)
        return dict(row, sha256=digest(data))
    except (OSError, ValueError, cv2.error):
        return None


def build(split, n):
    pool = iter(candidates(split))
    items = []
    from itertools import islice

    with ThreadPoolExecutor(5) as workers:
        while len(items) < n:
            batch = list(islice(pool, min(n - len(items), 16)))
            if not batch:
                break
            items.extend(r for r in workers.map(acquire, batch) if r)
    print(split, len(items))
    if len(items) < n:
        raise RuntimeError("Insufficient downloads")
    (ROOT / (split + ".json")).write_text(
        json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return items


def photo(item):
    data = (ROOT / (item["id"] + ".jpg")).read_bytes()
    if digest(data) != item["sha256"]:
        raise ValueError("wrong photograph")
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    rng = np.random.default_rng(int(item["id"], 16))
    h, w = bgr.shape[:2]
    side = int(min(w, h) * rng.uniform(0.83, 1.0))
    x, y = int(rng.integers(w - side + 1)), int(rng.integers(h - side + 1))
    return cv2.resize(
        bgr[y : y + side, x : x + side], (288, 288), interpolation=cv2.INTER_AREA
    )


def examples(path, items):
    path.mkdir(parents=True, exist_ok=True)
    lines = [
        "Open Images V4 · Flickr · CC BY 2.0",
        CC,
        "Originals cropped to a random square and resized to 288 x 288 for the puzzle game.",
        "CC BY attribution only applies to these photographs. No endorsement implied.",
        "",
    ]
    for i, item in enumerate(items, 1):
        name = f"photo{i:02}.bmp"
        if not cv2.imwrite(str(path / name), photo(item)):
            raise OSError(name)
        lines.append(f"{name}  {item['author']}  {item['url']}")
    (path / "CREDITS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=SPLITS, default="practice")
    a.add_argument("--count", type=int, default=24)
    a.add_argument("--out", type=Path)
    args = a.parse_args()
    if not 1 <= args.count <= 1000 or (
        args.out and (args.count > 99 or args.split != "practice")
    ):
        raise ValueError("invalid size or split")
    frames = build(args.split, args.count)
    if args.out:
        examples(args.out, frames)
