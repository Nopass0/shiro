"""Fetch and check a single Golos Farfield development shard.

SberDevices Golos, training data prepared by bond005. See docs/stop.md for
the source, copyright, license and conditions. No recordings are included.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import requests

SOURCE = "bond005/sberdevices_golos_100h_farfield"
REV = "c93949f7140beef4adc404e7b54841e957f81c54"
SHARDS = {
    "dev": (
        "validation-00000-of-00001-fd7b65d8512dcdb5.parquet",
        85607466,
        "2afc5eca8dbbc7525e99605978eb9a71f66b39e89d92a50747a023cf1f33f4e6",
    ),
    "train0": (
        "train-00000-of-00003-066abd799f2fa68d.parquet",
        286497814,
        "d1bcd8dbcaf74eb62300d9e007e5fd4de50290c8b8089bdda9147def46428a6d",
    ),
    "train1": (
        "train-00001-of-00003-5a54f288ebe5fa98.parquet",
        287913935,
        "8f1d6e4d5ba06ab92787b509fb267fad221a4eba9e52bdc6d4b8d11f224d2ced",
    ),
    "train2": (
        "train-00002-of-00003-d00e7bb216665874.parquet",
        287323350,
        "2af697f1d552c27faff9f18a803b7b047bc9826162549b803f6d3426d71577f6",
    ),
}


def checked(folder, key):
    name, size, digest = SHARDS[key]
    file = folder / name
    if file.stat().st_size != size:
        raise ValueError(f"incorrect file length for {key}")
    with file.open("rb") as raw:
        if hashlib.file_digest(raw, "sha256").hexdigest() != digest:
            raise ValueError(f"wrong file digest for {key}")
    return file


def get(folder, key):
    name, size, digest = SHARDS[key]
    url = f"https://huggingface.co/datasets/{SOURCE}/resolve/{REV}/data/{name}"
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / name
    if file.exists():
        return checked(folder, key)
    part = folder / (name + ".tmp")
    sha = hashlib.sha256()
    with requests.get(url, stream=True, timeout=(20, 90)) as res:
        if res.status_code != 200:
            raise ValueError(f"download error {res.status_code} for {key}")
        with part.open("wb") as out:
            for chunk in res.iter_content(2**20):
                if out.tell() + len(chunk) > size:
                    raise ValueError("too much data")
                out.write(chunk)
                sha.update(chunk)
        if sha.hexdigest() != digest or part.stat().st_size != size:
            raise ValueError("unexpected contents")
    os.replace(part, file)
    return file


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("keys", nargs="+", choices=SHARDS)
    a = p.parse_args()
    for key in a.keys:
        print(key, get(a.folder, key), flush=True)


if __name__ == "__main__":
    main()
