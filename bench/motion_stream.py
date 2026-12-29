"""Direct VPT stream to CPU feature cache. Retain no raw video or labels beyond arrays."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import tarfile
import tempfile
import time
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from scripts.vpt_stream import actions, cache_path, decode, scan, split, video

from .motion_cache import FEATURES, kernel


def build(root, manifest, jobs=2, limit=0, parts=("train", "dev", "test"), *, pin=None):
    """Validate an existing manifest, or explicitly pin a new archive sample.

    Pinning always rechecks the publisher's split, TAR offset, actions digest,
    frame count and byte size at the hardcoded publisher revision. Existing
    digests cannot be replaced. Metadata come from each completed cache when
    resuming an interrupted download, with no additional video transfers.
    """
    if pin is not None and (pin.exists() or pin.resolve() == manifest.resolve()):
        raise ValueError("pin must be a new file")
    rows = json.loads(manifest.read_bytes())
    if not 1 <= jobs <= 4 or limit < 0:
        raise ValueError("invalid jobs or episode limit")
    selected = [r for r in rows if r["part"] in parts]
    if not selected or any(
        len({r[k] for r in rows}) != len(rows)
        for k in (
            ("episode", "sha256", "actions_sha256")
            if pin is None
            else ("episode", "actions_sha256")
        )
    ):
        raise ValueError("missing or duplicate episodes")
    if pin is not None:
        if limit or len(selected) != len(rows):
            raise ValueError("pin each sample in its entirety")
        if any("sha256" in r or "axis_agreement" in r for r in rows):
            raise ValueError("cannot repin an existing digest")
    for row in rows:
        cache_path(root, row["episode"])
        if (
            row["fold"] not in ("train", "test")
            or row["part"] not in ("dev", "train", "test")
            or (row["fold"] == "test") != (row["part"] == "test")
            or row["count"] <= 1
            or row["count"] > 20000
        ):
            raise ValueError("invalid publisher split or episode length")
    root.mkdir(exist_ok=True, parents=True)
    missing = [r for r in selected if not cache_path(root, r["episode"]).is_file()]
    folds = split() if missing else {}
    use, sha = kernel()

    def one(row):
        name = row["episode"]
        path = cache_path(root, name)
        if path.is_file():
            with np.load(path, allow_pickle=False) as z:
                x, y = z["x"], z["y"]
                saved = json.loads(z["meta"].tobytes())
                if pin is not None:
                    row.update(
                        sha256=saved["sha256"], axis_agreement=saved["axis_agreement"]
                    )
                if (
                    saved != row
                    or z["kernel"].item() != sha
                    or not np.isfinite(x).all()
                    or not np.isfinite(y).all()
                    or x.dtype != np.float16
                    or y.dtype != np.float32
                    or x.shape != (row["count"], FEATURES)
                    or y.shape != (row["count"], 11)
                ):
                    raise ValueError("incompatible cache")
            return 0
        audit, labels = scan(row["group"], row["shard"], folds, row["offset"])
        if folds.get(name) != row["fold"] or any(row[k] != v for k, v in audit.items()):
            raise ValueError("VPT input changed")
        y, exact = actions(labels)
        if len(y) != row["count"] or (
            pin is None and (row["axis_agreement"] != exact or len(row["sha256"]) != 64)
        ):
            raise ValueError("label checksum or axis mismatch")
        with tempfile.TemporaryDirectory(dir=root) as directory:
            movie = Path(directory) / "source.mp4"
            digest = video(row, movie)
            if pin is not None:
                row.update(sha256=digest, axis_agreement=exact)
            if digest != row["sha256"] or movie.stat().st_size != row["bytes"]:
                raise ValueError("movie digest or size")
            frame = decode(movie, len(y))
            a = use(frame).astype("e")
            if a.shape != (len(y), FEATURES) or not np.isfinite(a).all():
                raise ValueError("unaligned feature tensor")
            tmp = Path(directory) / "episode.npz"
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    x=a,
                    y=y,
                    meta=np.frombuffer(json.dumps(row).encode(), "B"),
                    kernel=sha,
                )
            os.replace(tmp, path)
        return row["bytes"]

    # Interleave the sources, giving priority to train and then validation.
    seen = Counter()
    pairs = []
    for r in selected:
        group = (r["part"], r["group"])
        pairs.append((parts.index(group[0]), seen[group], r["episode"], r))
        seen[group] += 1
    selected = [r for _, _, _, r in sorted(pairs)][: limit or len(selected)]
    elapsed = time.monotonic()
    good = used = count = 0
    fail = []
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        results = {pool.submit(one, r): r for r in selected}
        for f in concurrent.futures.as_completed(results):
            row = results[f]
            try:
                used += f.result()
            except (
                OSError,
                BadZipFile,
                KeyError,
                ValueError,
                RuntimeError,
                tarfile.TarError,
                subprocess.SubprocessError,
            ) as error:
                fail.append(row["episode"])
                print("failure", row["episode"], type(error).__name__, flush=True)
                if len(fail) >= 4 and not good:
                    for a in results:
                        a.cancel()
                    break
            else:
                good += 1
                count += row["count"]
                print(
                    f"{good}/{len(selected)} {row['part']} {row['episode']} {count} frames {used / 1e9:.3f} GB {time.monotonic() - elapsed:.1f} s",
                    flush=True,
                )
    if fail:
        raise RuntimeError("failed episodes " + str(fail))
    if pin is not None:
        digests = {r["sha256"] for r in rows}
        if len(digests) != len(rows) or any(len(d) != 64 for d in digests):
            raise ValueError("duplicate or incomplete movie digests")
        with pin.open("x", encoding="utf-8") as f:
            f.write(json.dumps(rows, indent=2) + "\n")
    return used, count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/cache/motion"))
    p.add_argument("--manifest", type=Path, default=Path("data/vpt_manifest.json"))
    p.add_argument(
        "--pin",
        type=Path,
        help="Pin SHA-256 and label alignment for an audited new set",
    )
    p.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--parts",
        nargs="+",
        choices=("train", "dev", "test"),
        default=["train", "dev", "test"],
    )
    a = p.parse_args()
    build(a.out, a.manifest, a.jobs, a.limit, a.parts, pin=a.pin)


if __name__ == "__main__":
    main()
