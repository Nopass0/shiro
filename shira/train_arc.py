"""Fit the local ARC ranker from demonstrations and generated puzzles only."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np

from scripts.arc_data import SEED, fingerprint, load
from shira.arc import (
    HIDDEN,
    MODEL,
    N_FEATURES,
    VERSION,
    _features,
    _logits,
    _Search,
    _validated,
)

GENERATORS = (
    "reflect",
    "rotate",
    "transpose",
    "double",
    "tile",
    "stamp",
    "crop",
    "holes",
    "line",
    "fall",
    "invert",
    "swap",
    "intersection",
    "xor",
    "union",
    "overlay",
    "symmetry",
    "count",
    "diagonal",
    "pattern",
    "outline",
    "mirror_tile",
    "neighbors",
    "isolated",
    "priority",
)


def synthetic(rng, kind, n_examples):
    """Independent miniature generators without a call into the solving grammar."""
    colors = rng.choice(np.arange(1, 10), 5, replace=False).astype(np.uint8)
    p, q, r, separator, extra = map(int, colors)
    palette = np.array([p, q, r], np.uint8)
    stable = bool(rng.integers(2))
    shape = tuple(int(x) for x in rng.integers(3, 7, 2))

    def pair(i):
        h, w = shape if stable else tuple(int(x) for x in rng.integers(3, 7, 2))
        a = rng.choice(palette, size=(h, w))
        a[rng.random((h, w)) < 0.64] = 0
        a[0, 0] = p
        if i == 0 and rng.random() < 0.4:
            a = np.maximum(a, a[:, ::-1])
        if kind == "reflect":
            b = a[:, ::-1]
        elif kind == "rotate":
            b = np.rot90(a, k=-1)
        elif kind == "transpose":
            b = a.T
        elif kind == "double":
            b = np.repeat(np.repeat(a, 2, axis=1), 2, axis=0)
        elif kind == "tile":
            b = np.tile(a, (2, 2))
        elif kind == "mirror_tile":
            strip = np.hstack([a, np.fliplr(a)])
            b = np.vstack([strip, np.flipud(strip)])
        elif kind == "stamp":
            a = a[:3, :3]
            b = np.kron((a != 0).astype(np.uint8), a)
        elif kind == "crop":
            b = a.copy()
            b[-1, -1] = q
            pad = tuple(tuple(int(x) for x in rng.integers(1, 4, 2)) for _ in range(2))
            a = np.pad(b, pad)
        elif kind == "holes":
            a = np.zeros((h + 2, w + 2), np.uint8)
            a[1:-1, 1:-1] = p
            a[2:-2, 2:-2] = 0
            b = a.copy()
            b[2:-2, 2:-2] = q
        elif kind == "line":
            a[:] = 0
            b = a.copy()
            for j in range(0, h, 2):
                l, u = sorted(int(x) for x in rng.choice(w, 2, replace=False))
                c = int(rng.choice(palette))
                a[j, l] = a[j, u] = c
                b[j, l : u + 1] = c
        elif kind == "fall":
            b = np.zeros_like(a)
            for j in range(w):
                values = a[:, j][a[:, j] != 0]
                b[h - len(values) :, j] = values
        elif kind == "invert":
            a = (a != 0).astype(np.uint8) * p
            b = np.where(a == 0, p, 0)
        elif kind == "swap":
            b = np.where(a == p, q, np.where(a == q, p, a))
        elif kind in ("intersection", "xor", "union", "overlay", "priority"):
            left = a != 0
            right = rng.random(a.shape) < 0.45
            a = np.hstack((left * p, np.full((h, 1), separator, np.uint8), right * q))
            if kind == "intersection":
                b = (left & right) * extra
            elif kind == "xor":
                b = (left ^ right) * r
            elif kind == "union":
                b = (left | right) * r
            elif kind == "overlay":
                b = np.where(left, p, right * q)
            else:
                b = np.where(right, q, left * p)
        elif kind == "symmetry":
            b = np.hstack([a, a[:, ::-1]])
            a = b.copy()
            j = int(rng.integers(0, w - 1))
            a[:, j : j + 2] = separator
        elif kind == "count":
            a = (a != 0).astype(np.uint8) * p
            b = np.full((1, np.count_nonzero(a)), p, np.uint8)
        elif kind == "diagonal":
            y, x = np.indices((h + 2, w + 2))
            b = palette[(y + x) % 3]
            a = b.copy()
            a[y + x >= 3] = 0
        elif kind == "pattern":
            b = np.tile(a[:2, :3], (3, 2))
            a = b.copy()
            a[1:3, 2:4] = separator
        elif kind == "outline":
            a[:] = 0
            a[0, 0] = a[-1, -1] = p
            b = a.copy()
            b[0, :] = b[-1, :] = b[:, 0] = b[:, -1] = p
        elif kind in ("neighbors", "isolated"):
            a = (a != 0).astype(np.uint8) * p
            padded = np.pad(a != 0, 1)
            counts = (
                padded[:-2, 1:-1].astype(int)
                + padded[2:, 1:-1]
                + padded[1:-1, :-2]
                + padded[1:-1, 2:]
            )
            if kind == "neighbors":
                b = np.where((counts > 0) & (a == 0), q, a)
            else:
                b = np.where((counts == 0) & (a != 0), q, a)
        else:
            raise ValueError("Unknown generator")
        return {
            "input": a.astype(np.uint8).tolist(),
            "output": b.astype(np.uint8).tolist(),
        }

    samples = [pair(i) for i in range(n_examples + 1)]
    return samples[:-1], samples[-1]


def _cases(tasks, count, seed):
    # The official question and its target never enter a training fold.
    for index, task in enumerate(tasks.values()):
        examples = task["train"]
        for i, held in enumerate(examples):
            yield 0, index, examples[:i] + examples[i + 1 :], held
        if len(examples) >= 3:
            yield 0, index, examples[:1], examples[-1]
    rng = np.random.default_rng(seed)
    for index in range(count):
        kind = GENERATORS[index % len(GENERATORS)]
        train, query = synthetic(rng, kind, int(rng.integers(1, 4)))
        yield 1, index, train, query


def collect(tasks, count, seed=SEED):
    xs = []
    labels = []
    origins = []
    groups = []
    folds = []
    prior = []
    attempts = [0, 0]
    for row, (source, index, examples, query) in enumerate(_cases(tasks, count, seed)):
        attempts[source] += 1
        inputs, outputs, test = _validated(examples, query["input"])
        search = _Search(inputs, outputs, test, float("inf"), lambda: False)
        # Freeze the candidates used by the shipped ranker. Secondary rules
        # run only on abstentions and must not change its training corpus.
        hypotheses = search.run(base_only=True)
        if not hypotheses:
            continue
        features = _features(search, hypotheses)
        # Only now read the held-out demonstration label.
        reference = np.asarray(query["output"], np.uint8)
        xs.append(features)
        for item in hypotheses:
            labels.append(float(np.array_equal(item.output, reference)))
            origins.append(source)
            groups.append(row)
            folds.append(index % 8)
            prior.append(item.heuristic)
        if row % 300 == 0:
            print("cases", row, "candidates", len(labels), flush=True)
    if not xs:
        raise RuntimeError("No examples for ranker")
    return {
        "x": np.vstack(xs).astype(np.float32),
        "y": np.array(labels, np.float32),
        "source": np.array(origins, np.int32),
        "group": np.array(groups, np.int32),
        "fold": np.array(folds, np.int32),
        "prior": np.array(prior, np.float32),
        "attempts": np.array(attempts, np.int32),
    }


def _summary(data, mask, params=None):
    ids = data["group"][mask]
    labels = data["y"][mask]
    values = data["prior"][mask].copy()
    if params is not None:
        values += 0.65 * np.clip(_logits(params, data["x"][mask]), -5.0, 5.0)
    borders = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
    n = pos = first = second = third = ambiguous = 0
    for start, end in itertools.pairwise(borders):
        if start == end:
            continue
        n += 1
        ambiguous += int(end - start > 1)
        order = np.argsort(-values[start:end], kind="stable")
        ranked = labels[start:end][order]
        first += int(ranked[0])
        second += int(np.any(ranked[:2]))
        third += int(np.any(ranked[:3]))
        pos += int(np.any(ranked))
    return {
        "with_candidate": n,
        "ambiguous": ambiguous,
        "possible": pos,
        "correct_first": first,
        "correct_two": second,
        "correct_three": third,
    }


def _pairs(labels, groups):
    pos = []
    neg = []
    weight = []
    borders = np.r_[0, np.flatnonzero(np.diff(groups)) + 1, len(groups)]
    for start, end in itertools.pairwise(borders):
        y = labels[start:end]
        if len(y) < 2 or not y.any():
            continue
        positive = start + int(y.argmax())
        other = start + np.flatnonzero(y == 0)
        pos.extend([positive] * len(other))
        neg.extend(other)
        weight.extend([1 / len(other)] * len(other))
    w = np.asarray(weight, np.float32)
    return (
        np.asarray(pos, np.int32),
        np.asarray(neg, np.int32),
        w / max(float(w.sum()), 1.0),
    )


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30.0, 30.0)))


def fit(data, seed=SEED, epochs=100, validation=True):
    """Full-batch Adam. Binary correctness and pairwise within-task preference."""
    mask = data["fold"] != 0 if validation else np.ones(len(data["y"]), bool)
    x, y = data["x"][mask], data["y"][mask]
    groups = data["group"][mask]
    freq = np.bincount(groups)[groups]
    factors = (1 / freq).astype(np.float32)
    source = data["source"][mask]
    for kind in (0, 1):
        local = source == kind
        if local.any():
            factors[local] /= factors[local].sum()
    factors /= factors.sum()
    positive, negative, pairweight = _pairs(y, groups)
    rng = np.random.default_rng(seed)
    weights = {
        "w1": rng.normal(0, 0.14, (N_FEATURES, HIDDEN)).astype(np.float32),
        "b1": np.zeros(HIDDEN, np.float32),
        "w2": rng.normal(0, 0.18, HIDDEN).astype(np.float32),
        "b2": np.zeros(1, np.float32),
    }
    m = {k: np.zeros_like(v) for k, v in weights.items()}
    v = {k: np.zeros_like(a) for k, a in weights.items()}
    for step in range(1, epochs + 1):
        hidden = np.tanh(x @ weights["w1"] + weights["b1"])
        logits = hidden @ weights["w2"] + weights["b2"]
        error = (_sigmoid(logits) - y) * factors
        if len(positive):
            diff = logits[negative] - logits[positive]
            derivative = 0.6 * _sigmoid(diff) * pairweight
            np.add.at(error, negative, derivative)
            np.add.at(error, positive, -derivative)
        dh = error[:, None] * weights["w2"][None, :] * (1 - hidden**2)
        gradients = {
            "w2": hidden.T @ error,
            "b2": np.array([error.sum()], np.float32),
            "w1": x.T @ dh,
            "b1": dh.sum(axis=0),
        }
        rate = 0.021 * (0.15 + 0.85 * (1 - step / epochs))
        for key, g in gradients.items():
            if key.startswith("w"):
                g += 0.0015 * weights[key]
            m[key] = 0.9 * m[key] + 0.1 * g
            v[key] = 0.999 * v[key] + 0.001 * g * g
            adjusted = (m[key] / (1 - 0.9**step)) / (
                np.sqrt(v[key] / (1 - 0.999**step)) + 1e-7
            )
            weights[key] -= rate * adjusted
    return weights


def train(dest=Path("runs/arc"), synthetic_count=1000, epochs=100):
    start = time.perf_counter()
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    tasks = load("train")
    data = collect(tasks, synthetic_count)
    np.savez(dest / "ranker-training.npz", **data)
    trial = fit(data, epochs=epochs)
    diagnostics = {}
    for i, source in enumerate(("arc_demonstrations", "synthetic")):
        subset = data["source"] == i
        valid = subset & (data["fold"] == 0)
        diagnostics[source] = {
            "attempts": int(data["attempts"][i]),
            "rows": int(subset.sum()),
            "internal_holdout_heuristic": _summary(data, valid),
            "internal_holdout_neural": _summary(data, valid, trial),
        }
    # Fixed optimizer and epoch schedule. Refit on the entire training split.
    final = fit(data, epochs=epochs, validation=False)
    path = dest / MODEL
    np.savez(path, version=np.array(VERSION, np.int32), **final)
    report = {
        "scope": "ARC-AGI-1 training split demonstrations and generated tasks. Internal holdout before final refit.",
        "source": "data/training",
        "seed": SEED,
        "tasks": len(tasks),
        "id_digest": fingerprint(tasks),
        "held_out_official_answers_used_for_fit": False,
        "synthetic_generators": len(GENERATORS),
        "epochs": epochs,
        "architecture": [N_FEATURES, HIDDEN, 1],
        "activation": "tanh",
        "parameters": sum(v.size for v in final.values()),
        "file_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "diagnostics": diagnostics,
    }
    (dest / "training.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("runs/arc"))
    parser.add_argument("--synthetic", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(train(args.dest, args.synthetic, args.epochs), indent=2))
