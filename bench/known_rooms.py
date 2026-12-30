"""Pin mono acoustic interference from DEMAND before any experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent import futures
from pathlib import Path

import numpy as np

from scripts.get_noise import MANIFEST, NAMES, first, get

PIN = Path("data/manifests/known_rooms.json")


def download(home, name):
    values, audit = first(get(name), name)
    record = json.loads(MANIFEST.read_text())["recordings"][name]
    if any(record[k] != v for k, v in audit.items()):
        raise ValueError("unexpected DEMAND channel")
    x = np.rint(values * 32768).astype("<i2")
    if not np.array_equal(x.astype("f") / 32768, values):
        raise ValueError("channel precision")
    out = home / "room" / (name + ".pcm")
    out.write_bytes(x.tobytes())
    print(name, len(x), flush=True)
    return name, hashlib.sha256(x.tobytes()).hexdigest()


def load(home, name):
    pin = json.loads(PIN.read_text())[name]
    raw = (home / "room" / (name + ".pcm")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("room hash mismatch")
    return np.frombuffer(raw, "<i2").astype("f") / 32768


def prepare(home):
    (home / "room").mkdir(parents=True, exist_ok=True)
    with futures.ThreadPoolExecutor(3) as pool:
        receipts = dict(pool.map(lambda name: download(home, name), sum(NAMES, ())))
    if PIN.exists():
        if receipts != json.loads(PIN.read_text()):
            raise ValueError("unexpected interference")
    else:
        PIN.write_text(json.dumps(receipts, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--home", type=Path, required=True)
    prepare(p.parse_args().home)
