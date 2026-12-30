"""Проверить Rust на реальных формах. Без создания тестовых примеров в git."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
import subprocess
from pathlib import Path

import numpy as np

from .train_office_inflect import DATA_SHA, GAP, HIDDEN, SEED, WIDTH, N, features, parts


def scores(raw, rows):
    magic, width, hidden, n, scale = struct.unpack_from("<4sIHHf", raw)
    if (magic, width, hidden, n) != (b"SOI1", WIDTH, HIDDEN, N) or not 0 < scale <= 1:
        raise ValueError("Заголовок")
    vectors = np.frombuffer(raw, dtype="<f4", offset=16, count=2 * HIDDEN + 1)
    weights = np.frombuffer(raw, dtype="i1", offset=16 + 4 * len(vectors)).reshape(
        WIDTH, HIDDEN
    )
    ids = np.array([features(parts(x, y)) for x, y in rows])
    pooled = weights[ids].sum(axis=1, dtype=np.int32).astype("f") * scale
    np.maximum(0, pooled + vectors[:HIDDEN], out=pooled)
    logits = pooled * vectors[HIDDEN : 2 * HIDDEN]
    return vectors[-1] + logits.sum(axis=1, dtype=np.float32)


def verify(binary, dictionary):
    raw = dictionary.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA:
        raise ValueError("Источник словаря")
    rows = []
    rng = random.Random(SEED + 2047)
    for _, stem, suffixes in json.loads(raw)[34560:]:
        a, b = rng.sample(suffixes, 2)
        if parts(stem + a, stem + b):
            rows.extend([(stem + a, stem + b), (stem + b, stem + a)])
    data = Path("models/office-inflect.bin").read_bytes()
    rust = subprocess.run(
        [str(binary.resolve(strict=True))],
        input="".join(f"{x}\t{y}\n" for x, y in rows).encode(),
        capture_output=True,
        timeout=60,
        check=True,
    )
    y = np.array([float(s) for s in rust.stdout.splitlines()])
    z = scores(data, rows)
    tol = 0.00002
    if y.shape != z.shape or not np.all(np.isfinite(y)) or not np.all(np.isfinite(z)):
        raise ValueError("Размерность или нечисловой ответ")
    error = np.abs(y - z).max()
    changed = int(np.count_nonzero((y >= GAP) != (z >= GAP)))
    if error > tol or changed or not np.array_equal(y[::2], y[1::2]):
        raise ValueError("Потеря точности или симметрии")
    return {
        "examples": len(rows),
        "max_absolute": float(error),
        "tolerance": tol,
        "changed": changed,
        "symmetric": True,
        "model_sha256": hashlib.sha256(data).hexdigest(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("dictionary", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(verify(args.binary, args.dictionary), indent=2, ensure_ascii=False)
    )
