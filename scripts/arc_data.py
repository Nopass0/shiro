"""Read only the pinned ARC-AGI-1 training directory. Never unpack an archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

REVISION = "399030444e0ab0cc8b4e199870fb20b863846f34"
DIGEST = "cd77474113239c5a0a69a2192988ae6c8038b181d6d4cff17b8acaa70b56a15b"
ARCHIVE = Path("data/raw/arc/v1.tar.gz")
SEED = 1729
ROOT = f"ARC-AGI-{REVISION}/"
TRAIN = ROOT + "data/training/"
# Display examples are selected solely among the 320 fitting tasks.
DEMO = (
    "6150a2bd",
    "0d3d703e",
    "67e8384a",
    "1e0a9b12",
    "0520fde7",
    "d364b489",
    "007bbfb7",
    "05269061",
    "6e82a1ae",
    "f25ffba3",
    "22168020",
    "2013d3e2",
)
NOTICE = f"""ARC-AGI-1 training examples
Created by François Chollet. Licensed under Apache License 2.0.
https://github.com/fchollet/ARC-AGI/tree/{REVISION}/data/training
The twelve JSON files are byte-for-byte copies of individual training tasks.
Shiro's solver, rankings and interface are independent work.
Original license in LICENSE.txt (source tree), licenses/ARC-AGI-LICENSE.txt (app).
"""


def _trusted(path):
    with Path(path).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != DIGEST:
            raise ValueError("Only the pinned ARC-AGI-1 source is supported")


def _order(key, seed):
    return hashlib.sha256(f"shiro-arc-v1:{seed}:{key}".encode("ascii")).digest()


def _members(archive, subset, seed):
    if subset not in ("train", "dev"):
        raise ValueError("Use only train or dev from the training directory")
    rows = {
        member.name[-13:-5]: member
        for member in archive
        if member.name.startswith(TRAIN)
        and re.fullmatch(r"[0-9a-f]{8}\.json", member.name[len(TRAIN) :])
        and member.isfile()
        and 0 < member.size <= 128 * 1024
    }
    if len(rows) != 400:
        raise ValueError("Expected all 400 original training tasks")
    ids = sorted(rows, key=lambda key: _order(key, seed))
    selected = ids[:320] if subset == "train" else ids[320:]
    return {key: rows[key] for key in selected}


def _read(archive, member):
    if member is None or not member.isfile():
        raise ValueError("Expected a regular input file")
    with archive.extractfile(member) as f:
        return f.read()


def load(subset="train", *, path=ARCHIVE, seed=SEED):
    """Return a stable split with no access to other tasks' payloads."""
    _trusted(path)
    with tarfile.open(path, "r:gz") as archive:
        rows = _members(archive, subset, seed)
        ordered = sorted(rows, key=lambda k: rows[k].offset)
        values = {key: json.loads(_read(archive, rows[key])) for key in ordered}
        return {key: values[key] for key in rows}


def fingerprint(tasks):
    return hashlib.sha256("\n".join(sorted(tasks)).encode("ascii")).hexdigest()


def describe(tasks):
    return {
        "n": len(tasks),
        "id_digest": fingerprint(tasks),
        "examples": sum(len(t["train"]) for t in tasks.values()),
        "questions": sum(len(t["test"]) for t in tasks.values()),
        "example_counts": dict(
            sorted(Counter(len(t["train"]) for t in tasks.values()).items())
        ),
    }


def demo(dest=Path("data/arc"), *, path=ARCHIVE):
    _trusted(path)
    with tarfile.open(path, "r:gz") as archive:
        allowed = _members(archive, "train", SEED)
        if len(set(DEMO)) != 12 or len(DEMO) != 12 or not set(DEMO) <= allowed.keys():
            raise ValueError("Check the 12 display examples against the fitting split")
        records = {key: _read(archive, allowed[key]) for key in DEMO}
        license_text = _read(archive, archive.getmember(ROOT + "LICENSE"))
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    for key, raw in records.items():
        (dest / (key + ".json")).write_bytes(raw)
    (dest / "LICENSE.txt").write_bytes(license_text)
    (dest / "NOTICE.txt").write_bytes(NOTICE.encode("utf8"))
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    options = parser.parse_args()
    if options.demo:
        print(demo())
    else:
        print(
            json.dumps(
                {
                    "seed": SEED,
                    "train": describe(load("train")),
                    "dev": describe(load("dev")),
                },
                indent=2,
            )
        )
