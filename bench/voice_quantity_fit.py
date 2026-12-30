"""Train a small diagnostic for Russian vowel prominence on private cl15 data.

This diagnostic never enters synthesis. Every target word is left out of
training, and the original cl15 validation split is retained. The labels are
derived from the corpus stress text and alignments, not human judgements.
"""

from __future__ import annotations

import re

import numpy as np
from scipy.special import expit

from bench.voice_agreement import target
from bench.voice_cadence_fit import sources
from bench.voice_clock import entries
from bench.voice_quantity_board import DEVELOPMENT, TRANSFER
from shira.mel_dialogue import CENTRES

VOWELS = "аеёиоуыэюя"
ANALYSED = "аоеиыуюя"
CENTERS = np.array(
    [
        185,
        300,
        490,
        690,
        910,
        1160,
        1450,
        1770,
        2090,
        2450,
        2840,
        3260,
        3730,
        4200,
        4800,
        5500,
        6300,
        7350,
        8760,
        10350,
    ],
    dtype="f",
)


def bands():
    axis = np.arange(len(CENTERS))
    pos = np.interp(CENTRES, CENTERS, axis)
    b = np.maximum(0.0, 1 - np.abs(pos[:, None] - axis[None, :])).astype("f")
    return b / b.sum(0)


BANDS = bands()


def slots(stress, spans):
    plain = stress.replace("+", "")
    marked = np.array(
        [
            c == "ё" or (i > 0 and stress[i - 1] == "+")
            for i, c in enumerate(stress)
            if c != "+"
        ]
    )
    edges = np.r_[0, np.cumsum(spans)]
    for m in re.finditer("[а-яё]+", plain):
        a, b = m.span()
        vowels = [i for i in range(a, b) if plain[i] in VOWELS]
        if len(vowels) < 2 or marked[a:b].sum() != 1:
            continue
        for i in vowels:
            if plain[i] in ANALYSED and 2 <= spans[i] <= 28:
                yield (plain[i], m[0], marked[i], edges[i], edges[i + 1])


def project(mel, spans):
    """Sample three points near each vowel. Twenty broad bands per point."""
    a, b = np.asarray(spans, dtype=int).T
    u = b - a
    if not np.all((a >= 0) & (b <= len(mel)) & (u > 0)):
        raise ValueError("invalid vowel alignment")
    pos = a[:, None] - 0.5 + np.linspace(0.12, 0.88, 3) * u[:, None]
    lo = pos.astype("i4").clip(0, len(mel) - 1)
    hi = np.minimum(lo + 1, len(mel) - 1)
    w = (pos - lo).clip(0, 1).astype("f")
    y = mel @ BANDS
    comp = y[lo] * (1 - w[:, :, None]) + y[hi] * w[:, :, None]
    centered = comp - np.mean(comp, axis=(1, 2), keepdims=True)
    level = np.log(np.exp(mel * 2).sum(1))
    amp = (level[lo] * (1 - w) + level[hi] * w) - np.percentile(level, 90)
    return np.column_stack([np.log(u), amp, centered.reshape(len(u), -1)]).astype("f4")


def train(root):
    from scripts.speech_shards import restore

    excluded = {
        target(text)[1].replace("+", "") for _, _, text in DEVELOPMENT + TRANSFER
    }
    features, labels = [], []
    for i, (group, part, _, row) in enumerate(entries(root, sources(root))):
        if group != "direct" and (row["cer"] > 0.04 or row["alignment"] < 0.73):
            continue
        if part == "train" and i % 5:
            continue
        text = row["stress"]
        d = np.array(
            [n for c, n in zip(text, row["dur"], strict=True) if c != "+"], dtype=int
        )
        selected = [
            (sym, tag, a, b)
            for sym, word, tag, a, b in slots(text, d)
            if word not in excluded
        ]
        if selected:
            features.append(
                project(restore(row["mel"]), [(a, b) for _, _, a, b in selected])
            )
            labels.extend([(sym, tag, part == "valid") for sym, tag, _, _ in selected])
    x = np.vstack(features).astype("f8")
    sym, tag, valid = map(np.asarray, zip(*labels, strict=True))
    report = {}
    models = {}
    for letter in ANALYSED:
        tr = (sym == letter) & ~valid
        val = (sym == letter) & valid
        models[letter] = {}
        report[letter] = {"train_vowels": int(tr.sum()), "valid_vowels": int(val.sum())}
        for name, start in (("spectral", 1), ("duration_spectral", 0)):
            beta = fit(x[tr, start:], tag[tr].astype("f8"))
            predicted = x[val, start:] @ beta[1:] + beta[0] >= 0
            expected = tag[val]
            recall = [
                float(np.mean(predicted[expected == v] == v)) for v in (False, True)
            ]
            report[letter][name] = {
                "accuracy": round(float(np.mean(predicted == expected)), 5),
                "balanced_accuracy": round(float(np.mean(recall)), 5),
            }
            models[letter][name] = (start, beta)
    return models, report


def fit(x, y):
    """Binary logistic ridge regression using eight Newton steps in 64 dimensions."""
    mean = x.mean(0)
    scale = x.std(0).clip(0.001)
    g = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    beta = np.zeros(g.shape[1])
    reg = np.eye(len(beta)) * 0.03 * len(y)
    reg[0, 0] = 0
    for _ in range(8):
        pr = expit(g @ beta)
        grad = g.T @ (pr - y) + reg @ beta
        h = g.T @ ((pr * (1 - pr))[:, None] * g) + reg
        beta -= np.linalg.solve(h, grad)
    weights = beta[1:] / scale
    return np.r_[beta[0] - weights @ mean, weights]
