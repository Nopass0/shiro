"""Check the second independent, author-disjoint camera pointing benchmark.

Only public Open Images JPEGs are read. The bundled metadata is used for
checksums, label validation and attribution, never as a download location.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from bench.window_lens_cache import STORE as LENS
from bench.window_lens_cache import author
from bench.window_photo_cache import RECORDS, verify
from scripts.open_puzzles import CC, IMAGES, ROOT, digest
from shira.panel import polygon
from shira.window_lens import supported

STORE = Path("data/window-swift/photos.json")
ARCHIVE = "b44de2ee4aab742a416d9e6a670171df23bb020cf5b7a1a9b33907d7e09b1436"
PRIOR = (
    *RECORDS,
    ("reports/photo_targets.json", None, "credits"),
    (str(LENS), None, "photos"),
)


def identities(values):
    return (
        author(values),
        values["author"].strip().casefold(),
        values["sha256"],
    )


def registry():
    raw = STORE.read_bytes().replace(b"\r\n", b"\n")
    if digest(raw) != ARCHIVE:
        raise ValueError("Independent test labels changed")
    document = json.loads(raw)
    if document["license"] != CC:
        raise ValueError("Unexpected license")
    seen, accounts, names, checksums = set(), set(), set(), set()
    for name, _, field in PRIOR:
        rows = json.loads(Path(name).read_text("utf8"))[field]
        seen.update(rows)
        for v in rows.values():
            account, credit, sha = identities(v)
            accounts.add(account)
            names.add(credit)
            checksums.add(sha)
    for f in [*Path("data").glob("panel_*.json"), Path("data/photo_labels.json")]:
        seen.update(json.loads(f.read_text("utf8")))
    for key, v in document["photos"].items():
        if (
            not re.fullmatch(r"[a-f0-9]{16}", key)
            or not re.fullmatch(r"[a-f0-9]{64}", v["sha256"])
            or not re.fullmatch(
                r"https://www\.flickr\.com/photos/[^/ ]+/\d+/?", v["url"]
            )
        ):
            raise ValueError("Invalid Open Images entry")
        account, credit, sha = identities(v)
        if (
            key in seen
            or account in accounts
            or not credit
            or credit in names
            or sha in checksums
        ):
            raise ValueError("Repeated image, author or prior study overlap")
        seen.add(key)
        accounts.add(account)
        names.add(credit)
        checksums.add(sha)
        w, h = v["size"]
        if not 32 <= min(w, h) <= 1080 or max(w, h) > 1920:
            raise ValueError("Outside client image bounds")
        corners = None
        if "corners" in v:
            corners = np.float32(v["corners"]).reshape(4, 2)
            polygon(corners / np.float32([w - 1, h - 1]))
        elif not v.get("text"):
            raise ValueError("No labels")
        questions = set()
        for label, x, y, r, b in v.get("text", []):
            if not supported(label) or not (0 <= x < r <= w and 0 <= y < b <= h):
                raise ValueError("Bad annotation")
            if label.casefold() in questions:
                raise ValueError("Repeated question")
            questions.add(label.casefold())
            if (
                corners is not None
                and cv2.pointPolygonTest(corners, ((x + r) * 0.5, (y + b) * 0.5), False)
                < 0
            ):
                raise ValueError("Text outside display")
        yield key, v


def archive():
    for key, row in registry():
        blob = (ROOT / (key + ".jpg")).read_bytes()
        if digest(blob) != row["sha256"]:
            raise ValueError("JPEG changed")
        photo = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        if photo is None or list(photo.shape[1::-1]) != row["size"]:
            raise ValueError("Unexpected JPEG dimensions")
        q = None
        if "corners" in row:
            q = polygon(
                np.float32(row["corners"]).reshape(4, 2) / (np.float32(row["size"]) - 1)
            )
        yield key, photo, q, row.get("text", [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    counts = Counter()
    for key, row in registry():
        url = IMAGES.replace("/validation/", "/train/").format(key)
        status = verify(ROOT / (key + ".jpg"), row["sha256"], url, args.download)
        counts[status] += 1
        counts["photos_with_text"] += int("text" in row)
        counts["targets"] += len(row.get("text", []))
        counts["panels"] += int("corners" in row)
    print(dict(counts))
    if counts["missing"]:
        raise SystemExit("Missing JPEGs. Fetch the selected images with --download.")


if __name__ == "__main__":
    main()
