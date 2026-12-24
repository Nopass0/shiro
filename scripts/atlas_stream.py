"""Read bounded byte ranges of the 71 GB OS-Atlas Windows ZIP.

Only complete, stored PNG entries with verified CRCs and known filenames are
decoded. Keep small crops, never save the original screenshots.
"""

import argparse
import hashlib
import io
import os
import random
import struct
import time
import zlib
from pathlib import Path

import ijson
import numpy as np
import requests
from PIL import Image

from scripts.get_data import CORPORA, RAW

PART = 20_971_520_000
TOTAL = 71_445_374_387
MIB = 1 << 20


def ranges(count=96, mb=28, seed=244):
    if not (1 <= mb <= 96 and 1 <= count <= 800):
        raise ValueError("invalid stream bounds")
    rng = random.Random(seed)
    for i in range(count):
        offset = rng.randrange(TOTAL * i // count, TOTAL * (i + 1) // count)
        part = offset // PART
        offset %= PART
        yield part, min(offset, min(PART, TOTAL - PART * part) - mb * MIB), mb * MIB


def chunk(part, offset, n):
    repo, rev, _, _, _ = CORPORA["windows"]
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/desktop_domain/windows_image_a{chr(97 + part)}"
    for attempt in range(5):
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={offset}-{offset + n - 1}"},
                stream=True,
                timeout=(15, 80),
            ) as r:
                r.raise_for_status()
                if r.status_code != 206 or not r.headers["Content-Range"].startswith(
                    f"bytes {offset}-{offset + n - 1}/"
                ):
                    raise ValueError("server does not support requested byte range")
                buf = r.raw.read(n + 1)
                if len(buf) != n:
                    raise IOError("short read")
                return buf
        except (requests.RequestException, IOError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def entries(buf):
    pos = 0
    while True:
        off = buf.find(b"PK\x03\x04", pos)
        if off < 0 or off + 30 > len(buf):
            return
        _, _, flags, method, _, _, crc, size, rawlen, n, x = struct.unpack_from(
            "<4s5H3I2H", buf, off
        )
        start = off + 30 + n + x
        end = start + size
        pos = off + 4
        if flags or method or not (0 < size == rawlen <= 8 * MIB) or end > len(buf):
            continue
        name = buf[off + 30 : off + 30 + n].decode("utf8", "replace")
        if not name.endswith(".png"):
            continue
        png = buf[start:end]
        if zlib.crc32(png) != crc:
            raise IOError("CRC failed")
        yield name, png
        pos = end


def annotations(path):
    out = {}
    with path.open("rb") as f:
        for item in ijson.items(f, "item", use_float=True):
            out[item["img_filename"]] = [
                (el["instruction"], el["bbox"])
                for el in item["elements"]
                if len(el["instruction"]) < 55
                and "@" not in el["instruction"]
                and "://" not in el["instruction"]
                and 0 < el["bbox"][2] - el["bbox"][0] < 0.12
                and 0 < el["bbox"][3] - el["bbox"][1] < 0.18
            ]
    return out


def compact(png, elements):
    with Image.open(io.BytesIO(png)) as im:
        if im.width * im.height > 5_000_000:
            raise ValueError("oversize crop")
        gray = im.convert("L")
        for name, box in elements:
            x, y, w, h = [
                int(round(v * s)) for v, s in zip(box, [im.width, im.height] * 2)
            ]
            if min(w - x, h - y) < 9:
                continue
            tile = gray.crop((x, y, w, h))
            if tile.getextrema()[1] - tile.getextrema()[0] < 24:
                continue
            yield (
                name,
                np.asarray(tile.resize((40, 40), Image.Resampling.BILINEAR)),
                (w - x, h - y),
            )


def run(cache, count, mb):
    cache.mkdir(parents=True, exist_ok=True)
    meta = annotations(RAW / "windows.json")
    written = 0
    for i, job in enumerate(ranges(count, mb)):
        path = cache / f"atlas-{count}-{mb}-{i:04}.npz"
        if path.exists():
            continue
        data = chunk(*job)
        labels = []
        crops = []
        dims = []
        ids = []
        for name, png in entries(data):
            if not meta.get(name):
                continue
            for label, crop, dim in compact(png, meta[name]):
                labels.append(label)
                crops.append(crop)
                dims.append(dim)
                ids.append(name.split("_sub")[0])
        digest = hashlib.sha256(data).hexdigest()
        del data
        with path.with_suffix(".part").open("wb") as f:
            np.savez_compressed(
                f,
                labels=np.array(labels, dtype="U56"),
                crops=np.asarray(crops, dtype=np.uint8),
                dims=np.asarray(dims, np.int32),
                ids=np.asarray(ids, dtype="U72"),
                job=job,
                sha=digest,
            )
        os.replace(path.with_suffix(".part"), path)
        written += len(labels)
        print(i, len(labels), written, digest[:9], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=96)
    p.add_argument("--mb", type=int, default=28)
    p.add_argument("--cache", type=Path, default=Path("data/cache/atlas"))
    a = p.parse_args()
    run(a.cache, a.count, a.mb)
