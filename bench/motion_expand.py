"""Draw disjoint extra episodes using metadata only, before accessing their frames."""

import argparse
import hashlib
import json
from pathlib import Path


def select(prior, rows):
    seen = {r["episode"] for r in prior}
    hashes = {r["actions_sha256"] for r in prior}
    extra = []
    for row in rows:
        if row["episode"] in seen:
            continue
        if row["actions_sha256"] in hashes:
            raise ValueError("repeated labels")
        if row["fold"] not in ("train", "test"):
            raise ValueError("unknown split")
        seen.add(row["episode"])
        hashes.add(row["actions_sha256"])
        # A stable hash is independent of download order and action frequencies.
        bucket = hashlib.sha256(("motion-2:" + row["episode"]).encode()).digest()[0]
        part = "test" if row["fold"] == "test" else "dev" if bucket < 24 else "train"
        extra.append(dict(row, part=part))
    return extra


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True, type=Path)
    p.add_argument("--prior", type=Path, default=Path("data/vpt_manifest.json"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = select(
        json.loads(args.prior.read_bytes()), json.loads(args.index.read_bytes())
    )
    args.out.mkdir(exist_ok=True, parents=True)
    for group in ("fit", "exam"):
        part = [r for r in data if (r["part"] == "test") == (group == "exam")]
        (args.out / (group + ".json")).write_text(json.dumps(part, indent=2) + "\n")
        for split in ["train", "dev", "test"]:
            rows = [r for r in part if r["part"] == split]
            if rows:
                print(
                    split,
                    len(rows),
                    sum(r["count"] for r in rows),
                    sum(r["bytes"] for r in rows),
                )
