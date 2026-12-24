"""ESC-10, CC BY. Test-only recordings from a pinned commit, no republishing."""

from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import io
import re
import time
from pathlib import Path

import requests

REV = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/" + REV + "/"
SHA = "ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246"
ROOT = Path("data/raw/esc10")


def acquire():
    ROOT.mkdir(exist_ok=True, parents=True)
    raw = requests.get(URL + "meta/esc50.csv", timeout=30).content
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("ESC metadata checksum")
    rows = [
        r for r in csv.DictReader(io.StringIO(raw.decode())) if r["esc10"] == "True"
    ]
    if len(rows) != 400:
        raise ValueError("expected 400 ESC-10 clips")
    share = ROOT / "index.csv"
    with share.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    def fetch(row):
        name = row["filename"]
        if not re.fullmatch("[0-9A-Za-z-]+[.]wav", name):
            raise ValueError("bad clip")
        p = ROOT / name
        if p.exists() and p.stat().st_size == 441044:
            return
        for i in range(5):
            try:
                r = requests.get(URL + "audio/" + name, timeout=30)
                r.raise_for_status()
                if r.content[:4] != b"RIFF" or not 441000 <= len(r.content) <= 450000:
                    raise ValueError("bad size")
                p.write_bytes(r.content)
                return
            except (requests.RequestException, ValueError):
                if i == 4:
                    raise
                time.sleep(2**i)

    with concurrent.futures.ThreadPoolExecutor(5) as ex:
        for i, _ in enumerate(ex.map(fetch, rows)):
            if i % 40 == 39:
                print(i + 1, flush=True)


def fleurs():
    from .get_data import fetch

    rev = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
    base = "data/ru_ru/"
    table = fetch(
        (
            "google/fleurs",
            rev,
            base + "dev.tsv",
            "fleurs/dev.tsv",
            "8e6be8c301fcdf2df3a99219c9c6ab643cf10e36",
        )
    )
    audio = fetch(
        (
            "google/fleurs",
            rev,
            base + "audio/dev.tar.gz",
            "fleurs/dev.tar.gz",
            "4dc533cd0f312f749bd6d0fe968f3183288d938e07ed97dc141d9f10570457f9",
        )
    )
    return table, audio


def commands():
    from .get_data import fetch

    repo = "artur-muratov/multilingual-speech-commands-3lang-raw"
    revision = "0a1e90d8c6783dc5376ecc9089d32dd75f44ed99"
    meta = requests.get(
        f"https://huggingface.co/api/datasets/{repo}/revision/{revision}?blobs=true",
        timeout=60,
    ).json()
    if meta["sha"] != revision:
        raise ValueError("unpinned revision")
    rows = [
        (repo, revision, name, "speech/" + name, rec["lfs"]["sha256"])
        for rec in meta["siblings"]
        if re.fullmatch("ru/[a-z]+/[0-9-]+[.]wav", name := rec["rfilename"])
        and rec["size"] in (32042, 32044)
    ]
    with concurrent.futures.ThreadPoolExecutor(5) as ex:
        for i, _ in enumerate(ex.map(fetch, rows), 1):
            if i % 100 == 0:
                print(i, len(rows), flush=True)


if __name__ == "__main__":
    acquire()
    fleurs()
    commands()
