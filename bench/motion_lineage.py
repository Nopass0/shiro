"""Recording audit for experiments on pinned public VPT archives.

Only compare session hashes in memory. Do not print or persist aliases,
session identifiers, timestamps, game settings or images.
"""

from __future__ import annotations

import json
import re
import tarfile
from pathlib import Path

from scripts import vpt_stream as stream

BASES = (Path("data/vpt_manifest.json"), Path("data/vpt_expanded.json"))
# Header offsets only. No labels or frame bytes were used to select them.
# Use in this order, no replacements after session checks.
CANDIDATES = (
    ("c07/00576", 11, 653809152, 654648320, 146859736),
    ("c07/05190", 88, 93457408, 94278656, 93986566),
    ("c07/05249", 89, 0, 815104, 134449257),
    ("c07/06025", 102, 664291840, 665139200, 150436219),
    ("c08/00807", 14, 391008256, 391880704, 129107838),
    ("c09/00210", 5, 281643008, 282455552, 134791975),
)


def entries():
    return [
        {
            "episode": uid,
            "group": uid[:3],
            "shard": shard,
            "offset": offset,
            "start": start,
            "bytes": size,
            "fold": "test",
        }
        for uid, shard, offset, start, size in CANDIDATES
    ]


def reference():
    return [
        r for p in BASES for r in json.loads(p.read_bytes()) if r["fold"] == "train"
    ]


def archive(r):
    return r["group"], r["shard"]


def verify_names(fold):
    train = reference()
    group_ids = {r["episode"] for r in train}
    prior = {archive(r) for r in train}
    seen = set()
    if (
        len(train) != 447
        or len(group_ids) != len(train)
        or any(fold[i] != "train" for i in group_ids)
    ):
        raise ValueError("reference split")
    for row in entries():
        name = row["episode"]
        if (
            fold.get(name) != "test"
            or name in group_ids
            or archive(row) in prior | seen
            or row["bytes"] > 150 * 1024**2
            or row["offset"] >= row["start"]
        ):
            raise ValueError("untrusted test identity")
        seen.add(archive(row))
        group_ids.add(name)


def session(row):
    filepath = stream.source(*archive(row))
    pos = row["start"] + 512 * ((row["bytes"] + 511) // 512)
    # info.json is the first member after frames.mp4. Read only this small
    # byte range to establish lineage. Never extract a TAR or raw metadata.
    data = stream.piece(filepath, pos, 512 + 8192)
    member = tarfile.TarInfo.frombuf(data[:512], "utf8", "strict")
    if (
        not member.isfile()
        or member.name != row["episode"] + "/info.json"
        or not 1 <= member.size <= 64 * 1024
    ):
        raise ValueError("info member")
    if member.size > 8192:
        info = stream.piece(filepath, pos + 512, member.size)
    else:
        info = data[512 : 512 + member.size]
    record = json.loads(info)
    sid = record.get("session_id")
    if not isinstance(sid, str) or not sid.strip():
        raise ValueError("missing session")
    return stream.digest(sid.strip().casefold().encode())


def identities(fetch=session):
    """Only the booleans/counts may leave this function."""
    baseline = {fetch(row) for row in reference()}
    seen = set()
    rows = []
    for entry in entries():
        sid = fetch(entry)
        overlap = sid in baseline
        duplicate = sid in seen
        rows.append(
            {
                "episode": entry["episode"],
                "same_session_as_training": overlap,
                "same_test_session": duplicate,
                "eligible": not (overlap or duplicate),
            }
        )
        seen.add(sid)
    return {
        "reference_recordings": len(reference()),
        "reference_sessions": len(baseline),
        "candidates": rows,
    }


def protected_files(paths):
    """Deny any previously recorded identifier, action checksum or video checksum."""
    hashes = set()
    ids = set()
    for path in paths:
        text = path.read_text(encoding="utf8")
        ids.update(re.findall(r"\bc\d\d/\d{5}\b", text))
        hashes.update(re.findall(r"\b[0-9a-f]{64}\b", text))
    return ids, hashes


def guard(row, ids, hashes):
    pair = {row["sha256"], row["actions_sha256"]}
    if (
        len(pair) != 2
        or any(not re.fullmatch(r"[0-9a-f]{64}", v) for v in pair)
        or row["episode"] in ids
        or hashes.intersection(pair)
    ):
        raise ValueError("duplicate recording, actions or video")
    ids.add(row["episode"])
    hashes.update(pair)
