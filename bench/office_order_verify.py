"""Одинаковая проверка весов на командных парах и данных разметки."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from bench.office_declension import read
from bench.office_declension_verify import index, lookup
from bench.office_word_order import annotated, synthetic
from bench.train_office_order import GATE, HIDDEN, MID, OUTPUTS, REV, WIDTH, N, features


def infer(blob, cases):
    prefix = struct.unpack_from("<4sHBBBBHf", blob)
    assert prefix[:-1] == (b"SOY1", WIDTH, HIDDEN, N, MID, OUTPUTS, 0)
    scale = prefix[-1]
    m = np.frombuffer(
        blob, dtype="<f4", offset=16, count=(1 + 2 * HIDDEN) * MID + OUTPUTS * (1 + MID)
    )
    w = np.frombuffer(blob, dtype="i1", offset=16 + m.nbytes).reshape(WIDTH, HIDDEN)
    u = (1 + 2 * HIDDEN) * MID
    a = m[:MID]
    b = m[MID:u].reshape(MID, 2 * HIDDEN)
    c = m[u : u + OUTPUTS]
    d = m[u + OUTPUTS :].reshape(OUTPUTS, MID)
    x = np.array([[features(s), features(t)] for s, t, *_ in cases])
    e = w[x].sum(axis=2).astype("f") * scale

    def run(z):
        h = np.maximum(0, z.reshape(len(z), -1) @ b.T + a)
        logits = h @ d.T + c
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        return prob / prob.sum(axis=1, keepdims=True)

    p = np.minimum(run(e), run(e[:, ::-1])[:, REV])
    selected = p.argmax(axis=1)
    return np.where(p.max(axis=1) >= GATE, selected, 0), p


def agree(a, b, k):
    required = [(0, 0), (2 | 4, 1), (1, 2 | 4), (8, 1), (1, 8)]
    left, right = required[k]
    return bool(a & left and b & right and not a & ~left and not b & ~right)


def masked(roots, cases, y):
    labels = []
    endings = ("ый", "ий", "ая", "яя", "ые", "ие", "ое", "ее", "ую", "юю")
    for (a, b, _), k in zip(cases, y, strict=True):
        x, t = lookup(roots, a, a)[0], lookup(roots, b, b)[0]
        exact = next((n for n in range(1, 5) if agree(x, t, n)), 0)
        proposal = 0
        if not exact:
            mod, word, head, direction = (x, a, t, 1) if t == 1 else (t, b, x, 2)
            if (
                head == 1
                and (not mod or (mod & 6 and not mod & 8))
                and len(word) >= 5
                and word.endswith(endings)
            ):
                proposal = direction
        labels.append(
            (exact, exact or proposal, exact or (proposal if proposal == k else 0))
        )
    return np.array(labels).T


def metrics(y, target):
    outcome = Counter()
    for true, pred in zip(target, y, strict=True):
        outcome["positive"] += int(true != 0)
        outcome["skip"] += int(true == 0)
        outcome["correct"] += int(true == pred != 0)
        outcome["wrong"] += int(true != pred and pred != 0)
        outcome["abstained"] += int(true != 0 and pred == 0)
    return dict(outcome)


def review(base, source, output, probe):
    roots = index(*read(source))
    train = annotated((base / "ud-train.conllu").read_bytes())
    seen = {
        tuple(sorted((a, b)))
        for split in ("train", "dev", "test")
        for a, b, k in synthetic(split)
    }
    seen.update(tuple(sorted((a, b))) for a, b, k in train)
    results = {}
    for key in ("dev", "test"):
        extra = annotated((base / f"ud-{key}.conllu").read_bytes(), key)
        rows = [row for row in extra if tuple(sorted(row[:2])) not in seen]
        seen.update(tuple(sorted(row[:2])) for row in rows)
        results[f"UD_{key}"] = rows
        results[f"own_{key}"] = synthetic(key)
    facts = {}
    for label in ("control", "joint"):
        blob = (output / f"{label}.bin").read_bytes()
        model = {"sha256": hashlib.sha256(blob).hexdigest(), "splits": {}}
        for name, cases in results.items():
            y, _ = infer(blob, cases)
            strict, suffix, z = masked(roots, cases, y)
            truth = np.array([k for a, b, k in cases])
            scores = {
                "initial": metrics(y, truth),
                "strict": metrics(strict, truth),
                "suffix": metrics(suffix, truth),
                "confirmed": metrics(z, truth),
            }
            if probe and label == "joint":
                stream = "".join(a + "\t" + b + "\n" for a, b, k in cases).encode()
                response = subprocess.run(
                    [str(probe.resolve(strict=True))],
                    input=stream,
                    capture_output=True,
                    check=True,
                    timeout=60,
                )
                got = np.array(
                    [
                        [int(v) for v in row.split()]
                        for row in response.stdout.splitlines()
                    ]
                )
                if (
                    got.shape != (len(y), 2)
                    or not np.array_equal(got[:, 0], y)
                    or not np.array_equal(got[:, 1], z)
                ):
                    raise ValueError("Различия распознавания слов")
                scores["rust_checked"] = len(y)
            model["splits"][name] = scores
        facts[label] = model
    return facts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--probe", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            review(a.directory, a.source, a.result, a.probe),
            ensure_ascii=False,
            indent=2,
        )
    )
