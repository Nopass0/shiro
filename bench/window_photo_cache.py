"""Verify or explicitly fetch only the CC BY JPEGs named in local manifests.

No URLs or file paths are accepted from the manifests. An absent or changed
image is always an error, never a substitution or automatic exclusion.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from scripts.open_puzzles import CC, IMAGES, ROOT, digest, get

RECORDS = (
    ("reports/panel_training_sources.json", "test", "credits"),
    ("reports/panel_more_sources.json", "train", "credits"),
    ("data/window-transfer/panels.json", "train", "photos"),
    ("data/window-transfer/challenge.json", "train", "photos"),
)


def registry():
    seen = set()
    for file, part, field in RECORDS:
        manifest = json.loads(Path(file).read_text("utf8"))
        if manifest["license"] != CC:
            raise ValueError("unexpected license")
        for key, entry in manifest[field].items():
            if (
                key in seen
                or not re.fullmatch(r"[a-f0-9]{16}", key)
                or not re.fullmatch(r"[a-f0-9]{64}", entry["sha256"])
                or entry["split"] not in ("train", "validation", "development", "audit")
            ):
                raise ValueError("invalid or repeated record")
            seen.add(key)
            yield key, entry["sha256"], entry["split"], part


def verify(dest, sha, url, download):
    if dest.exists():
        if digest(dest.read_bytes()) != sha:
            raise ValueError("wrong digest, existing file was left alone")
        return "existing"
    if not download:
        return "missing"
    data = get(url, 6 << 20)
    if not data.startswith(b"\xff\xd8\xff") or digest(data) != sha:
        raise ValueError("bad JPEG or changed digest")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as f:
        f.write(data)
    return "fetched"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--split", choices=("training", "development", "audit", "all"), default="all"
    )
    ap.add_argument(
        "--download", action="store_true", help="Fetch missing JPEGs from Open Images"
    )
    a = ap.parse_args()
    counts = Counter()
    for key, sha, split, part in registry():
        group = "training" if split in ("train", "validation") else split
        if a.split not in ("all", group):
            continue
        url = IMAGES.replace("/validation/", f"/{part}/").format(key)
        outcome = verify(ROOT / (key + ".jpg"), sha, url, a.download)
        counts[split, outcome] += 1
    for (split, outcome), n in sorted(counts.items()):
        print(split, outcome, n)
    if any(outcome == "missing" for _, outcome in counts):
        raise SystemExit("Missing JPEGs. Use --download to fetch the selected images.")


if __name__ == "__main__":
    main()
