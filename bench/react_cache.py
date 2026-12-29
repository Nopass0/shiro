"""Replay a frozen movement controller once and retain only causal network features.

Runs never cross the publisher's archive or episode boundaries. The numerical
cache is strictly local and safe to delete at the end of the experiment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.motion_study import index, sha

BASE = Path("models/motion/quiet.npz")
CONFIG = BASE.with_suffix(".json")
FAMILIES = ("manifest", "expanded", "expanded_test", "followup", "reaction")
DIMS = 50 + 4


def files(names):
    return {x: Path("data", f"vpt_{x}.json") for x in names}


def ids(part):
    roles = FAMILIES if part == "reaction" else FAMILIES[:2]
    catalog = index(files(roles))
    result = []
    for episode, (name, info) in catalog.items():
        if part == "reaction" and name != "reaction":
            continue
        if info["part"] != ("test" if part == "reaction" else part):
            continue
        result.append((episode, info))
    return sorted(result)


def make(source, cache, part, threads, batch):
    import torch

    from bench.motion_eval import load
    from scripts.vpt_stream import cache_path

    torch.set_num_threads(threads)
    digest = sha(BASE)
    assert digest == json.loads(CONFIG.read_text())["weights"]
    rows = ids(part)
    if not rows:
        raise ValueError("empty split")
    name = cache / part
    name.mkdir(exist_ok=True, parents=True)
    meta = {
        "version": 1,
        "base": digest,
        "part": part,
        "source_sha256": {
            k: sha(v)
            for k, v in files(FAMILIES if part == "reaction" else FAMILIES[:2]).items()
        },
        "episodes": [[k, info["count"]] for k, info in rows],
    }
    if (name / "info.json").exists():
        if json.loads((name / "info.json").read_text()) != meta:
            raise ValueError("stale cache")
        print(part, "ready")
        return
    n = sum(info["count"] for _, info in rows)
    net = load(BASE)
    dst = np.lib.format.open_memmap(
        name / "features.npy", mode="w+", dtype=np.float16, shape=(n, DIMS)
    )
    labels = np.lib.format.open_memmap(
        name / "truth.npy", mode="w+", dtype=np.float32, shape=(n, 11)
    )
    start = 0
    with torch.inference_mode():
        for now in range(0, len(rows), batch):
            group = rows[now : now + batch]
            ma = max(info["count"] for _, info in group)
            x = np.zeros((len(group), ma, 244), np.float32)
            spans = []
            for i, (episode, info) in enumerate(group):
                count = info["count"]
                with np.load(cache_path(source, episode), allow_pickle=False) as z:
                    if json.loads(z["meta"].tobytes()) != info:
                        raise ValueError("input mismatch")
                    x[i, :count] = z["x"]
                    labels[start : start + count] = z["y"]
                    dst[start : start + count, 50:] = x[i, :count, -4:]
                spans.append(start)
                start += count
            mem = None
            for j in range(0, ma, 96):
                v, mem = net(torch.from_numpy(x[:, j : j + 96]), mem)
                pred = v.numpy()
                for i, (_, info) in enumerate(group):
                    n0 = min(info["count"] - j, 96)
                    if n0 <= 0:
                        continue
                    off = spans[i] + j
                    dst[off : off + n0, :50] = pred[i, :n0]
            print(part, now + len(group), len(rows), start, flush=True)
    assert start == n
    dst.flush()
    labels.flush()
    (name / "info.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf8")


def read(root, part):
    p = root / part
    meta = json.loads((p / "info.json").read_text())
    if (
        meta["part"] != part
        or meta["base"] != sha(BASE)
        or meta["episodes"] != [[k, v["count"]] for k, v in ids(part)]
        or meta["source_sha256"]
        != {
            k: sha(v)
            for k, v in files(FAMILIES if part == "reaction" else FAMILIES[:2]).items()
        }
    ):
        raise ValueError("invalid cache")
    x = np.load(p / "features.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(p / "truth.npy", mmap_mode="r", allow_pickle=False)
    ends = np.cumsum([int(n) for _, n in meta["episodes"]])
    if x.shape != (ends[-1], DIMS) or y.shape != (ends[-1], 11):
        raise ValueError("incomplete cache")
    return x, y, [0, *ends[:-1].tolist()], meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument(
        "--parts",
        choices=("train", "dev", "reaction"),
        nargs="+",
        default=["dev", "train"],
    )
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    for split in a.parts:
        make(a.source, a.cache, split, a.threads, a.batch)
