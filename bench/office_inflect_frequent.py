"""Выучить дополнительное подтверждение падежа по числу разных основ."""

import argparse
import hashlib
import itertools
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from bench.train_office_inflect import DATA_SHA, SEED, parts, split_data

SUPPORT = 30
WEAK = 6.5


def pack(piece):
    stem, a, b = piece
    raw = stem + a.ljust(7, "\x00") + b.ljust(7, "\x00")
    if len(raw) != 16:
        raise ValueError("Неверный размер записи")
    return bytes(ord(x) - ord("а") + 1 if x != "\x00" else 0 for x in raw)


def collect(train):
    counts = Counter()
    for tag, stem, ends in train:
        if tag == "NOUN":
            # Повторяемость у разных основ, не частота встречаемости букв.
            counts.update(
                {
                    piece
                    for a, b in itertools.combinations(ends, 2)
                    if (piece := parts(stem + a, stem + b)) is not None
                }
            )
    chosen = {p for p, n in counts.items() if n >= SUPPORT}
    return chosen, counts


def evaluate(table, raw, counts, start, binary):
    # Те же пары, без переобучения сети и без дискретизации логитов.
    pieces = []
    x, _, kind = split_data(table[start : start + 3840], SEED + start, pieces=pieces)
    ids = x.numpy()
    kind = kind.numpy()
    scale = np.frombuffer(raw, dtype="<f4", offset=12, count=1)[0]
    coeff = np.frombuffer(raw, dtype="<f4", offset=16, count=25)
    weights = np.frombuffer(raw, dtype="i1", offset=116).reshape(-1, 12)
    pooled = weights[ids].sum(axis=1).astype("f") * scale + coeff[:12]
    y = coeff[-1] + (np.maximum(0, pooled) * coeff[12:24]).sum(axis=1)
    evidence = np.array([counts[p] for p in pieces])
    accepted = (y >= 7) | ((y >= WEAK) & (evidence >= SUPPORT))
    if binary:
        # Сохранить длину общей части >= 3 и последние две буквы. Префикс
        # длиннее двух букв не попадает в признаки. Проверяем и отрицания.
        probe = "".join(f"а{stem}{a}\tа{stem}{b}\n" for stem, a, b in pieces).encode(
            "utf8"
        )
        out = subprocess.run(
            [str(binary.resolve(strict=True)), "--decision"],
            input=probe,
            capture_output=True,
            check=True,
            timeout=45,
        )
        actual = [int(v) for v in out.stdout.splitlines()]
        if not np.array_equal(actual, accepted):
            raise ValueError("Rust вернул иные решения для пар форм.")

    def tally(mask):
        r, w, s = np.bincount(kind[mask], minlength=3).tolist()
        return {"right": r, "false_real": w, "false_mismatch": s}

    return {
        "examples": len(y),
        "baseline": tally(y >= 7),
        "accepted": tally(accepted),
        "rust_checked": len(y) if binary else 0,
        "comparisons": [
            {
                "support": n,
                "logit": lo,
                "added": tally((y < 7) & (y >= lo) & (evidence >= n)),
            }
            for n, lo in itertools.product([3, 5, 10, 20, 30], [0, 3, 5, 6, 6.5])
        ],
    }


def build(source, dest, binary=None):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA:
        raise ValueError("Неверный словарь")
    table = json.loads(raw)
    weights = Path("models/office-inflect.bin").read_bytes()
    chosen, counts = collect(table[:30720])
    packed = sorted(pack(piece) for piece in chosen)
    if len(packed) != len(set(packed)):
        raise ValueError("Совпадение разных переходов")
    data = b"".join(packed)
    report = {
        "source_sha256": DATA_SHA,
        "model_sha256": hashlib.sha256(weights).hexdigest(),
        "train_stems": 30720,
        "noun_stems": sum(row[0] == "NOUN" for row in table[:30720]),
        "distinct": len(counts),
        "support": SUPPORT,
        "weak": WEAK,
        "records": len(chosen),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "dev": evaluate(table, weights, counts, 30720, binary),
        "test": evaluate(table, weights, counts, 34560, binary),
    }
    with dest.open("xb") as stream:
        stream.write(data)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--probe", type=Path)
    spec = parser.parse_args()
    build(spec.source, spec.dest, spec.probe)
