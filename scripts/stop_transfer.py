"""Stream a pinned Google Speech Commands v2 tar into a bounded private cache.

No archive paths are extracted. Retain only 'stop' and a deterministic
subsample of other words. Keep official split lists and speaker ids local.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import tarfile
import time
import wave
from pathlib import Path

import numpy as np
import requests

URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
SIZE = 2428923189
DIGEST = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"
NAME = re.compile(r"([a-z]+)/([0-9a-f]{8})_nohash_([0-9]+)\.wav")
FILES = ("validation_list.txt", "testing_list.txt")


class Blocks:
    def __init__(self):
        self.pos = 0
        self.buf = b""
        self.sha = hashlib.sha256()
        self.http = requests.Session()
        self.start = time.perf_counter()

    def get(self):
        end = min(SIZE, self.pos + (32 << 20)) - 1
        for attempt in range(4):
            try:
                with self.http.get(
                    URL,
                    headers={
                        "Range": f"bytes={self.pos}-{end}",
                        "Accept-Encoding": "identity",
                    },
                    stream=True,
                    timeout=(16, 90),
                ) as r:
                    if (
                        r.status_code != 206
                        or r.headers.get("Content-Range")
                        != f"bytes {self.pos}-{end}/{SIZE}"
                    ):
                        raise ValueError(f"range at {self.pos}, {r.status_code}")
                    buf = r.raw.read(end + 1 - self.pos)
                    if len(buf) != end + 1 - self.pos:
                        raise ValueError("partial")
            except (OSError, ValueError, requests.RequestException) as exc:
                if attempt == 3:
                    raise
                print(self.pos, "retry", type(exc).__name__, flush=True)
                time.sleep(1 + attempt)
                continue
            self.pos += len(buf)
            self.sha.update(buf)
            self.buf = memoryview(buf)
            if (self.pos >> 20) % 256 == 0 or self.pos == SIZE:
                print(
                    "MB",
                    self.pos >> 20,
                    "s",
                    round(time.perf_counter() - self.start, 1),
                    flush=True,
                )
            return

    def read(self, size):
        if not self.buf and self.pos < SIZE:
            self.get()
        take = self.buf[:size]
        self.buf = self.buf[size:]
        return bytes(take)

    def close(self):
        self.http.close()


def audio(raw):
    with wave.open(io.BytesIO(raw), "rb") as fh:
        if (
            fh.getnchannels() != 1
            or fh.getsampwidth() != 2
            or fh.getframerate() != 16000
            or fh.getnframes() > 16000
        ):
            raise ValueError("audio format")
        a = np.frombuffer(fh.readframes(fh.getnframes()), "<i2")
    return np.pad(a, (0, 16000 - len(a)))


def keep(name, label):
    code = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
    return label == "stop" or code % 25 == 0


def export(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    stream = Blocks()
    rows = []
    official = {}
    try:
        with tarfile.open(mode="r|gz", fileobj=stream, bufsize=2**20) as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = member.name.removeprefix("./")
                if name in FILES:
                    if name in official or member.size > 1024 * 1024:
                        raise ValueError("list")
                    official[name] = set(
                        tar.extractfile(member).read().decode("ascii").splitlines()
                    )
                match = NAME.fullmatch(name)
                if not match or not keep(name, match[1]):
                    continue
                if member.size > 100000 or len(rows) >= 11000:
                    raise ValueError("too large")
                x = audio(tar.extractfile(member).read())
                rows.append((name, match[1], match[2], x))
        while stream.read(2**20):
            pass
        if stream.sha.hexdigest() != DIGEST:
            raise ValueError("archive hash")
    finally:
        stream.close()
    valid, test = [official[k] for k in FILES]
    if len(valid) < 9000 or len(test) < 9000 or valid & test:
        raise ValueError("split")
    names, labels, ids, data = zip(*rows, strict=True)
    split = np.array(
        [1 if n in valid else 2 if n in test else 0 for n in names], dtype="u1"
    )
    if len(names) != len(set(names)):
        raise ValueError("duplicate")
    if len(set(zip(ids, split.tolist(), strict=True))) != len(set(ids)):
        raise ValueError("speaker leak")
    a.out.parent.mkdir(exist_ok=True, parents=True)
    path = a.out.with_suffix(".part")
    with path.open("xb") as file:
        np.savez(
            file,
            wave=np.stack(data),
            label=np.asarray(labels),
            user=np.asarray(ids),
            split=split,
        )
    os.replace(path, a.out)
    print(
        len(names),
        np.bincount(split),
        np.bincount(split[np.array(labels) == "stop"]),
        len(set(ids)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    export(p.parse_args())
