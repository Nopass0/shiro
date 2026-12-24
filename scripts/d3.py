"""Sample D3 token embeddings used by authored commands with range requests.

The multimodal backbone is not downloaded, executed, or shipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from tokenizers import Tokenizer

from scripts.get_vision import download
from shira.corpus import dialogue
from shira.examples import KEYS, TEMPLATES, VALUES
from shira.language import LEXICON, clean

REV = "095a4124b05456ff2e51aa92f1e835b85293d023"
BASE = f"https://huggingface.co/seamon67/D3-Omni-Mini/resolve/{REV}/"
FILE = "model-00001-of-00002.safetensors"


def read(start, end):
    for attempt in range(4):
        try:
            with requests.get(
                BASE + FILE,
                headers={"Range": f"bytes={start}-{end - 1}"},
                timeout=90,
                stream=True,
            ) as r:
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range")
                    != f"bytes {start}-{end - 1}/4973332144"
                ):
                    raise IOError(f"range {start} unavailable {r.status_code}")
                block = r.content
                if len(block) != end - start:
                    raise IOError("short read")
                return block
        except (OSError, requests.RequestException):
            if attempt == 3:
                raise


def vocabulary():
    prompts = [q for _, _, examples, ans in dialogue() for q in examples + [ans]]
    prompts.extend(q for v in TEMPLATES.values() for q in v)
    prompts.extend([LEXICON, *VALUES, *KEYS])
    return sorted({s for q in prompts for s in clean(q).split()})


def extract(root, words):
    root.mkdir(parents=True, exist_ok=True)
    download(
        BASE + "tokenizer.json",
        root / "tokenizer.json",
        "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    )
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    ids = [tok.encode(" " + w, add_special_tokens=False).ids for w in words]
    head = read(0, 131072)
    size = struct.unpack_from("<Q", head)[0]
    meta = json.loads(head[8 : 8 + size])["language_model.embed_tokens.weight"]
    if (
        meta["shape"] != [248320, 2560]
        or meta["dtype"] != "BF16"
        or meta["data_offsets"] != [0, 1271398400]
    ):
        raise ValueError("wrong embedding")
    offset = size + 8
    table = sorted({n for a in ids for n in a})
    # Spend at most 4 MiB per request, no unused gap > 512 KiB.
    groups = []
    for n in table:
        if not groups or n - groups[-1][-1] > 102 or n - groups[-1][0] >= 810:
            groups.append([])
        groups[-1].append(n)
    print(
        "tokens",
        len(table),
        "groups",
        len(groups),
        "bytes",
        sum(g[-1] - g[0] + 1 for g in groups) * 5120,
        flush=True,
    )

    def fetch(g):
        path = root / f"{g[0]}-{g[-1]}.npz"
        if not path.exists():
            part = read(offset + g[0] * 5120, offset + (g[-1] + 1) * 5120)
            data = np.frombuffer(part, dtype="<u2").reshape(-1, 2560)[
                np.asarray(g) - g[0]
            ]
            np.savez(path, vectors=data, rows=g)
        with np.load(path, allow_pickle=False) as arr:
            if arr["rows"].tolist() != g:
                raise ValueError("invalid row list")
            return arr["vectors"]

    matrix = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i, (g, x) in enumerate(zip(groups, pool.map(fetch, groups))):
            matrix.update(zip(g, (x.astype(np.uint32) << 16).view(np.float32)))
            if (i + 1) % 20 == 0:
                print("received", i + 1, flush=True)
    vectors = np.array([np.mean([matrix[j] for j in row], axis=0) for row in ids])
    if not np.isfinite(vectors).all():
        raise ValueError("nonfinite")
    np.savez(root / "initial.npz", vectors=vectors, words=words)
    print(vectors.shape, vectors.std(), hashlib.sha256(vectors.tobytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=Path("data/cache/d3"), type=Path)
    args = p.parse_args()
    extract(args.root, vocabulary())
