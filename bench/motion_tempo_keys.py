"""Disjoint VPT blocks for the tempo study. Only public movement keys.

The optional cache readers consume existing, validated arrays when present.
The fallback fetches pinned, SHA-checked action annotations and no video.
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np

from bench import motion_imprint_pairs as pairs
from scripts import vpt_stream as vpt

CATALOG = {
    s: Path(f"data/vpt_{s}.json")
    for s in ("manifest", "expanded", "followup", "reaction")
}
PART = {
    "train": ("manifest",),
    "dev": ("manifest", "expanded"),
    "test": ("followup", "reaction"),
}
COHORTS = {"train": (130, 2070), "dev": (40, 632), "test": (54, 728)}
S = 160
BLOCK = 340


def rows(part):
    if part not in PART:
        raise ValueError("Unknown cohort")
    files = {k: json.loads(p.read_bytes()) for k, p in CATALOG.items()}
    known = {k: set() for k in ("episode", "sha256", "actions_sha256")}
    phases = {}
    for role, families in PART.items():
        items = sorted(
            (r for name in families for r in files[name] if r["part"] == role),
            key=lambda r: r["episode"],
        )
        if (len(items), sum(q["count"] // BLOCK for q in items)) != COHORTS[role]:
            raise ValueError("Unexpected episode or pair count")
        for r in items:
            if r["fold"] != ("test" if role == "test" else "train"):
                raise ValueError("Publisher split")
            for key, seen in known.items():
                if r[key] in seen:
                    raise ValueError("Repeated recording")
                seen.add(r[key])
        phases[role] = items
    return phases[part]


def pack(actions):
    if actions.shape[-1] != 7 or not np.isin(actions, (0, 1)).all():
        raise ValueError("Expected seven binary movement keys")
    return np.sum(actions * (1 << np.arange(7)), axis=-1).astype("u1")


def blocks(keys):
    if (
        keys.ndim != 1
        or len(keys) < BLOCK
        or keys.dtype != np.uint8
        or (keys > 127).any()
    ):
        raise ValueError("Incomplete movement data")
    full = keys[: len(keys) // BLOCK * BLOCK].reshape(-1, BLOCK)
    return np.stack((full[:, :S], full[:, -S:]), axis=1)


def public_keys(r):
    start = r["offset"]
    limit = r["start"] - start - 512
    if not (0 < limit <= 2**21):
        raise ValueError("Size of labels")
    data = vpt.piece(vpt.source(r["group"], r["shard"]), start, limit)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as stream:
        item = stream.getmember(r["episode"] + "/actions.jsonl")
        if not item.isfile() or item.size > limit:
            raise ValueError("Bad label member")
        raw = stream.extractfile(item).read()
    if vpt.digest(raw) != r["actions_sha256"]:
        raise ValueError("Publisher label hash")
    rows = []
    for line in raw.splitlines():
        entry = json.loads(line)
        rows.append([entry.get(k, 0) for k in vpt.KEYS[:7]])
    if len(rows) != r["count"]:
        raise ValueError("Stream length")
    return blocks(pack(np.asarray(rows)))


def cues_keys(root, r):
    path = root / "cues" / (r["episode"].replace("/", "-") + ".npz")
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        if (
            str(z["identity"]) != pairs.sha(Path("models/motion.npz"))
            or json.loads(z["info"].tobytes()) != r
            or z["y"].shape != (r["count"], 11)
        ):
            raise ValueError("Stale local key cache")
        return blocks(pack(z["y"][:, :7]))


def coach_keys(root, part):
    path = root / f"coach-{part}.npz"
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as z:
        if str(z["part"]) != part or str(z["weights"]) != pairs.sha(
            Path("models/motion/quiet.npz")
        ):
            raise ValueError("Unexpected demonstration source")
        a = pack(z["y"][..., :7])
        ids = z["ids"]
        starts = z["t"]
        if a.shape != (len(ids), 2, S) or starts.shape != ids.shape:
            raise ValueError("Malformed windows")
        result = {}
        for e in np.unique(ids):
            subset = np.flatnonzero(ids == e)
            order = subset[np.argsort(starts[subset])]
            if not np.array_equal(starts[order], np.arange(len(order)) * BLOCK):
                raise ValueError("Unexpected offsets")
            result[str(e)] = a[order]
    return result


def load(part, local=None):
    available = coach_keys(local, part) if local is not None else {}
    seq = []
    assignment = []
    catalog = rows(part)
    for i, r in enumerate(catalog):
        x = available.get(r["episode"])
        if x is None and local is not None:
            x = cues_keys(local, r)
        if x is None:
            x = public_keys(r)
        if x.shape != (r["count"] // BLOCK, 2, S):
            raise ValueError("Incomplete recording")
        seq.append(x)
        assignment.extend([i] * len(x))
    return np.concatenate(seq), np.asarray(assignment)


def signature(batch):
    a, ids = batch
    return vpt.digest(a.tobytes() + ids.astype("<i4").tobytes())
