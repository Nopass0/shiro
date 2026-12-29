"""Validate the independent monitor corpus without exposing a typed URL.

Only the predeclared Open Images CDN is used, and then only with --download.
No camera frames, recognition results or user data are uploaded.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from bench.window_photo_cache import RECORDS, verify
from scripts.camera_frames import subset
from scripts.open_puzzles import CC, IMAGES, ROOT, digest
from shira.panel import polygon

STORE = Path("data/window-lens/photos.json")
ARCHIVE = "ad4dba6d0f59ab3f61fb8a2dc2b3763d2c50d810ac815f9653eccd2946b66c22"


def author(row):
    return row["url"].split("/")[4].casefold()


def registry():
    records = STORE.read_bytes().replace(b"\r\n", b"\n")
    if digest(records) != ARCHIVE:
        raise ValueError("Hand-labelled targets changed")
    source = json.loads(records)
    if source["license"] != CC:
        raise ValueError("Unexpected license")
    seen, photographers = set(), set()
    prior = [*RECORDS, ("reports/photo_targets.json", None, "credits")]
    for path, _, field in prior:
        entries = json.loads(Path(path).read_text("utf8"))[field]
        seen.update(entries)
        photographers.update(author(v) for v in entries.values())
    for f in (*Path("data").glob("panel_*.json"), Path("data/photo_labels.json")):
        seen.update(json.loads(f.read_text("utf8")))
    for key, row in source["photos"].items():
        if (
            not re.fullmatch("[a-f0-9]{16}", key)
            or not re.fullmatch("[a-f0-9]{64}", row["sha256"])
            or not re.fullmatch(
                r"https://www\.flickr\.com/photos/[^/ ]+/\d+/?", row["url"]
            )
            or key in seen
            or author(row) in photographers
            or subset(row) != "train"
        ):
            raise ValueError("Invalid record or prior study overlap")
        seen.add(key)
        photographers.add(author(row))
        bucket = int(digest(("window-paper-v3:" + author(row)).encode())[:8], 16) % 5
        if row["split"] != ("test" if bucket < 2 else "dev"):
            raise ValueError("Incorrect photographer group")
        w, h = row["size"]
        if row["kind"] == "full":
            corners = np.float32(row["corners"]).reshape(4, 2)
            polygon(corners / np.float32([w - 1, h - 1]))
        elif "corners" in row or row["kind"] not in ("partial", "multiple", "other"):
            raise ValueError("Missing or malformed display class")
        for label, x, y, r, b in row.get("text", []):
            if not (label and 0 <= x < r <= w and 0 <= y < b <= h):
                raise ValueError("Malformed annotation")
            if (
                "corners" in row
                and cv2.pointPolygonTest(corners, ((x + r) * 0.5, (y + b) * 0.5), False)
                < 0
            ):
                raise ValueError("Text outside the display")
        yield key, row


def archive(split):
    for key, row in registry():
        if row["split"] != split:
            continue
        data = (ROOT / (key + ".jpg")).read_bytes()
        if digest(data) != row["sha256"]:
            raise ValueError("Unexpected image digest")
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None or tuple(img.shape[1::-1]) != tuple(row["size"]):
            raise ValueError("Unexpected image size")
        quad = None
        if "corners" in row:
            quad = polygon(
                np.float32(row["corners"]).reshape(4, 2) / (np.float32(row["size"]) - 1)
            )
        yield key, img, quad, row["kind"], row.get("text", [])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test", "all"), default="all")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    counts = Counter()
    for key, row in registry():
        if args.split not in (row["split"], "all"):
            continue
        url = IMAGES.replace("/validation/", "/train/").format(key)
        status = verify(ROOT / (key + ".jpg"), row["sha256"], url, args.download)
        counts[row["split"], status] += 1
    for (split, status), n in sorted(counts.items()):
        print(split, status, n)
    if any(s == "missing" for _, s in counts):
        raise SystemExit("Missing images. Use --download to fetch the selected set.")


if __name__ == "__main__":
    main()
