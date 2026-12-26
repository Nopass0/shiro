"""Sample the four OS-Atlas Windows ZIP volumes without retaining the archive.

Validate PNG names, bounds and CRC. Retain only small private training images and
the IDs needed to join them with the separately pinned OS-Atlas annotation file.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
import requests

REV = "e3a4c90c5f6129c25efdaa0671b08a11f7cb8f3f"
URL = (
    "https://huggingface.co/datasets/OS-Copilot/OS-Atlas-data/resolve/"
    + REV
    + "/desktop_domain/windows_image_a"
)
VOLUME = (20971520000, 20971520000, 20971520000, 8547094907)
SIG = b"PK\x03\x04"
IMAGE = re.compile(rb"([A-Za-z0-9_\-]{4,118}\.png)$")


def records(data):
    offset = 0
    while True:
        pos = data.find(SIG, offset)
        if pos < 0 or pos + 30 > len(data):
            break
        offset = pos + 4
        method, crc, size, raw, names, extra = struct.unpack_from(
            "<H4xIIIHH", data, pos + 8
        )
        file = data[pos + 30 : pos + 30 + names]
        begin = pos + 30 + names + extra
        if (
            not IMAGE.fullmatch(file)
            or not 400 < raw <= 16_000_000
            or not 0 < size <= 16_000_000
        ):
            continue
        if method not in (0, 8) or begin + size > len(data):
            continue
        b = data[begin : begin + size]
        if method == 8:
            b = zlib.decompressobj(-15).decompress(b, raw + 1)
        if len(b) != raw or zlib.crc32(b) != crc or b[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError("CRC, size or PNG signature mismatch")
        w, h = struct.unpack_from(">II", b, 16)
        if 240 <= w <= 4096 and 140 <= h <= 2700:
            yield file.decode("ascii"), b
        offset = begin + size


def fetch(job):
    volume, start, n = job
    end = start + n - 1
    for attempt in range(4):
        try:
            with requests.get(
                URL + "abcd"[volume],
                headers={"Range": f"bytes={start}-{end}"},
                stream=True,
                timeout=(8, 40),
            ) as r:
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range", "").casefold()
                    != f"bytes {start}-{end}/{VOLUME[volume]}"
                ):
                    raise OSError("unexpected range " + str(r.status_code))
                data = b"".join(r.iter_content(1024 * 1024))
                if len(data) != n:
                    raise OSError("short range")
            return data
        except (requests.RequestException, OSError):
            if attempt == 3:
                raise


def run(a):
    cv2.setNumThreads(1)
    if not 4 <= a.windows <= 320 or not 1 <= a.mb <= 32 or a.windows * a.mb > 4096:
        raise ValueError("at most 4096 MiB in ranges")
    a.root.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(a.seed)
    n = a.mb * 2**20
    jobs = [
        (k % 4, int(rng.integers(0, (VOLUME[k % 4] - n) // 65536)) * 65536, n)
        for k in range(a.windows)
    ]

    def process(index):
        job = jobs[index]
        path = a.root / f"part{index:03}.json"
        if path.exists():
            cache = json.loads(path.read_text())
            if cache["range"] != list(job):
                raise ValueError("parameters changed")
            return cache
        data = fetch(job)
        results = []
        for name, b in records(data):
            img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            dst = a.root / (name[:-4] + ".jpg")
            ratio = min(1.0, a.side / max(h, w))
            if ratio < 1:
                img = cv2.resize(
                    img,
                    (round(w * ratio), round(h * ratio)),
                    interpolation=cv2.INTER_AREA,
                )
            ok, x = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise ValueError("JPEG")
            dst.write_bytes(x.tobytes())
            results.append([name, w, h, hashlib.sha256(b).hexdigest()])
        obj = {
            "range": list(job),
            "hash": hashlib.sha256(data).hexdigest(),
            "images": results,
        }
        path.with_suffix(".part").write_text(json.dumps(obj))
        path.with_suffix(".part").replace(path)
        return obj

    names = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(process, range(len(jobs)))):
            for name, w, h, digest in result["images"]:
                names[name] = [w, h, digest, i]
            if i % 5 == 0:
                print("progress", i + 1, len(names), flush=True)
    (a.root / "frames.json").write_text(json.dumps(names, sort_keys=True))
    print("total", len(names), a.mb * a.windows, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/atlas"))
    p.add_argument("--windows", type=int, default=108)
    p.add_argument("--mb", type=int, default=16)
    p.add_argument("--side", type=int, default=1280)
    p.add_argument("--seed", type=int, default=71219)
    run(p.parse_args())
