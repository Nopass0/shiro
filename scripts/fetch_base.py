import argparse
import hashlib
import os
import time
from pathlib import Path

import requests

from shira.text_codec import BASE, CHECKSUM, REV


def fetch(root, block=False):
    base, rev, files = BASE, REV, CHECKSUM
    if block:
        from shira.diffusion import CAUSAL, CAUSAL_REV, CAUSAL_SHA

        base, rev, files = CAUSAL, CAUSAL_REV, CAUSAL_SHA
    root.mkdir(parents=True, exist_ok=True)

    def valid(p, sha):
        if not p.is_file():
            return False
        with p.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == sha

    for name, sha in files.items():
        dst = root / name
        if valid(dst, sha):
            continue
        part = root / (name + ".part")
        for attempt in range(4):
            try:
                url = f"https://huggingface.co/{base}/resolve/{rev}/{name}"
                with requests.get(url, stream=True, timeout=(10, 120)) as r:
                    r.raise_for_status()
                    with part.open("wb") as f:
                        for chunk in r.iter_content(1024 * 1024):
                            if f.tell() + len(chunk) > 1_600_000_000:
                                raise ValueError("oversize file")
                            f.write(chunk)
                if not valid(part, sha):
                    raise ValueError(f"wrong checksum for {name}")
                os.replace(part, dst)
                break
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        print("verified", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data/raw/dllm"))
    p.add_argument("--block", action="store_true")
    a = p.parse_args()
    fetch(
        Path("data/raw/causal")
        if a.block and a.root == Path("data/raw/dllm")
        else a.root,
        a.block,
    )
