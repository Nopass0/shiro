"""Cache the causal pre-motor visual embedding for the motion timing experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bench.motion_eval import load
from bench.react_cache import BASE, ids, read, sha
from scripts.vpt_stream import cache_path


def vision(source, cache, part):
    x, _, starts, meta = read(cache, part)
    net = load(BASE)
    hidden, embed, _, _ = net.config
    out = cache / part / "visual.npy"
    proof = out.with_suffix(".json")
    hidden_dim = hidden + embed
    proof.unlink(missing_ok=True)
    features = np.lib.format.open_memmap(
        out, mode="w+", dtype=np.float16, shape=(len(x), hidden_dim)
    )
    rows = ids(part)
    with torch.inference_mode():
        for j in range(0, len(rows), 16):
            group = rows[j : j + 16]
            ma = max(info["count"] for _, info in group)
            batch = np.zeros((len(group), ma, 244), dtype="f")
            for i, (episode, info) in enumerate(group):
                with np.load(cache_path(source, episode), allow_pickle=False) as z:
                    if json.loads(z["meta"].tobytes()) != info:
                        raise ValueError("source mismatch")
                    batch[i, : info["count"]] = z["x"]
            prev = None
            for n in range(0, ma, 128):
                encoded = torch.relu(
                    net.encoder(torch.from_numpy(batch[:, n : n + 128]))
                )
                memory, prev = net.memory(encoded, prev)
                state = torch.cat([encoded, memory], -1).numpy()
                for i, (_, info) in enumerate(group):
                    size = min(info["count"] - n, 128)
                    if size <= 0:
                        continue
                    offset = starts[i + j] + n
                    features[offset : offset + size] = state[i, :size]
            if j % 64 == 0 or len(group) < 16:
                print(part, j + len(group), len(rows), flush=True)
    features.flush()
    proof.write_text(
        json.dumps({"meta": meta, "hidden": hidden, "embed": embed}, indent=1) + "\n"
    )


def open_vision(cache, part, meta):
    array = cache / part / "visual.npy"
    validation = json.loads(array.with_suffix(".json").read_text())
    if validation["meta"] != meta or meta["base"] != sha(BASE):
        raise ValueError("invalid validation source")
    z = np.load(array, mmap_mode="r", allow_pickle=False)
    d = validation["hidden"] + validation["embed"]
    if z.shape != (sum(n for _, n in meta["episodes"]), d):
        raise ValueError("visual shape mismatch")
    return z


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--parts", nargs="+", default=["dev", "train"])
    a = p.parse_args()
    torch.set_num_threads(1)
    for part in a.parts:
        vision(a.source, a.cache, part)
