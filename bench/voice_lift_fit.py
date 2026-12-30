"""Estimate the contour of spoken Russian questions from local cl15 pairs.

A robust residual regressor takes only an existing four-channel prediction,
orthographic stresses and the letter clock. The reference clock is used
during fitting. Live tests must separately check timing errors and audio.
The direct takes and validation shards never enter the solver.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path

import numpy as np

from bench.voice_cadence_fit import SEED, cache_tracks, examples, tracks, verify
from bench.voice_clock import ROOT, digest
from bench.voice_links import save
from shira.mel import letters
from shira.mel_cadence import confidence
from shira.mel_emphasis import SOURCE
from shira.mel_links import E, F, curve
from shira.mel_questions import segments


def anchor(plain, h, d, use, q):
    """Locate a confidently voiced centre close to intended final stress.

    An unstressed last syllable and a noisy coda are different offsets.
    Use the end of voicing as a second reference for the word-final vowel.
    Avoid taking a global mean of two disjoint voiced spans.
    """
    if len(use) < 16:
        return None
    w = confidence(q)
    keep = np.flatnonzero((w > 0.32) & (q[:, 2] > 0.10))
    if len(keep) < 6:
        return None
    mid = 2 * use + 1
    end = mid[keep[-1]]
    edges = np.cumsum(d)
    stop = min(len(plain), int(np.searchsorted(edges, mid[-1], side="right")) + 1)
    while stop and not plain[stop - 1].isalpha():
        stop -= 1
    a = plain.rfind(" ", 0, stop) + 1
    vowels = np.flatnonzero(h[a:stop, 1]) + a
    if not len(vowels):
        return None
    prominent = np.flatnonzero(h[a:stop, 2]) + a
    j = prominent[-1] if len(prominent) else vowels[-1]
    after = int(np.sum(vowels > j))
    raw = edges[j] - 0.5 * d[j]
    final = edges[vowels[-1]] - 0.5 * d[vowels[-1]]
    expect = max(raw - 22.0, min(raw + end - final - 4.0, end - 3.0))
    mass = w * np.clip(0.8 * q[:, 2] + 0.25, 0.0, 1.0)
    score = mass * np.exp(-0.5 * ((mid - expect) / 7.0) ** 2)
    if score.max() < 0.13:
        return None
    weight = mass * np.exp(-0.5 * ((mid - mid[np.argmax(score)]) / 3.8) ** 2)
    return mid - float(np.average(mid, weights=weight)), mid - end, after


def registers(q):
    w = confidence(q)
    vi = np.flatnonzero(w > 0.55)
    if len(vi) < 7:
        return None
    pitch = curve(q[:, 0] * F, w, 3)
    level = curve(q[:, 2] * E, w, 3)
    core = vi[: max(5, int(0.78 * len(vi)))]
    base, gain = np.median(pitch[core]), np.median(level[core])
    rel = np.column_stack([pitch - base, level - gain])
    return rel, w, float(base), float(gain)


def bell(t, m, s):
    return np.exp(-0.5 * ((t - m) / s) ** 2)


def features(q, kind, geo, clock, predicted):
    t, late, after = clock
    z, w, base, gain = predicted
    pitch, power = z.T
    phase = geo[:, 0]

    def constant(a):
        return np.full(len(t), a)

    def local(y, c, r=7):
        b = bell(t, c, r) * w
        return constant(float(b @ y) / max(0.15, b.sum()))

    accent = np.column_stack([bell(t, j, 7) for j in (-28, -16, -8, 0, 8, 16, 28)])
    last = np.column_stack([bell(late, j, 7) for j in (-32, -20, -10, -3)])
    end = bell(t, 3, 10)
    before = bell(t, -12, 10)
    stop = bell(late, -6, 8)
    low = local(pitch, -15)
    high = local(pitch, 3)
    body = local(pitch, -30, 14)
    p = pitch / 4.0
    db = power / 8.0
    plain = np.column_stack(
        [
            constant(1.0),
            constant(min(2, after)),
            constant(min(2.0, len(q) / 110)),
            constant(base / 4.0),
            constant((gain - 12) / 8.0),
            constant(kind == 1),
            constant(kind == 2),
            p,
            db,
            w,
            q[:, 3],
            phase,
            np.clip(t / 28, -1, 1),
            np.clip(late / 30, -1, 1),
            (q[:, 0] * F - base - pitch) / 2.0,
            (pitch - curve(pitch, w, 8)) / 2.0,
            np.gradient(pitch),
            np.gradient(power) / 4.0,
            (pitch - curve(pitch, w, 15)) / 3.0,
            (power - curve(power, w, 9)) / 6.0,
            local(pitch, 16) / 4.0,
            body / 4.0,
            low / 4.0,
            high / 4.0,
            local(power, 0) / 6.0,
            local(power, -15) / 6.0,
        ]
    )
    interactions = np.column_stack(
        [
            p,
            db,
            (high - low) / 4.0,
            high / 4.0,
            body / 4.0,
            constant(after == 0),
            constant(after > 1),
            constant(kind == 1),
            constant(kind == 2),
        ]
    )
    x = np.column_stack(
        [plain, accent, last, *[interactions * b[:, None] for b in (before, end, stop)]]
    )
    return np.clip(x, -3.0, 3.0).astype("f")


def select(z, w, t):
    """A reference pitch event used for training and stratified metrics only."""
    pitch = z[:, 0]
    centre = bell(t, 3, 6) * w
    pre = bell(t, -12, 6) * w
    if centre.sum() < 0.5 or pre.sum() < 0.5:
        return False
    high = float(centre @ pitch / centre.sum())
    low = float(pre @ pitch / pre.sum())
    return bool(high - low >= 1.35 and high >= -0.2)


def observations(data):
    for i, (part, text, q, truth) in enumerate(examples(data)):
        if "?" not in text:
            continue
        plain = text.replace("+", "")
        _, h, d = letters(text, data["d"][slice(*data["clock"][i : i + 2])])
        for words, use, kind, geo in segments(plain, h, d, q):
            pred = q[use]
            actual = truth[use]
            clock = anchor(plain, h, d, use, pred)
            source = registers(pred)
            goal = registers(actual)
            if clock is None or source is None or goal is None:
                continue
            t, late, after = clock
            keep = (source[1] > 0.5) & (goal[1] > 0.5) & (t >= -40) & (late >= -65)
            if keep.sum() < 6:
                continue
            positive = select(goal[0], goal[1], t)
            corr = goal[0] - source[0]
            x = features(pred, kind, geo, clock, source)
            info = np.column_stack(
                [np.full(len(use), a) for a in (i, kind, after, positive)] + [t, late]
            )
            yield part, x[keep], corr[keep], info[keep]


def independent(texts, parts):
    """Exclude whole train items containing a held-out question clause.

    Two different recordings can share one short question, e.g. "Правда?".
    A clause in both held-out partitions is still excluded from the solver.
    Keep the original validation and direct sets to compare both protocols.
    """

    def keys(text):
        return {
            "".join(c for c in clause.lower() if c.isalpha()).replace("ё", "е")
            for clause in re.findall(r"[^.!?]+\?", text)
        }

    clauses = [keys(text) for text in texts]
    held = set()
    for questions, part in zip(clauses, parts, strict=True):
        if part != "train":
            held.update(questions)
    train = {
        key
        for questions, part in zip(clauses, parts, strict=True)
        if part == "train"
        for key in questions
    }
    allowed = np.array(
        [
            part != "train" or held.isdisjoint(questions)
            for questions, part in zip(clauses, parts, strict=True)
        ]
    )
    return allowed, {
        "training_clauses": len(train),
        "held_out_clauses": len(held),
        "overlap": len(held.intersection(train)),
        "train_items_with_overlap": int((~allowed).sum()),
    }


def fit(x, y, weight):
    # Robust Huber approximation, one physical scale per channel.
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    out = np.zeros((x.shape[1], 2))
    for _ in range(6):
        for k, threshold in enumerate((1.6, 2.4)):
            err = y[:, k] - x @ out[:, k]
            w = weight * np.minimum(1.0, threshold / np.maximum(0.01, np.abs(err)))
            weighted = x.T * w
            out[:, k] = np.linalg.solve(
                weighted @ x + np.eye(x.shape[1]) * 230.0, weighted @ y[:, k]
            )
    return np.round(out, 6).astype("f")


def evaluate(x, y, info, heads):
    m = {"unchanged": np.zeros_like(y)}
    m.update({k: x @ w for k, w in heads.items()})
    summary = {}
    for key, mask in {
        "all": np.ones(len(info), bool),
        "polar": info[:, 1] == 0,
        "query": info[:, 1] == 1,
        "check": info[:, 1] == 2,
        "upward": info[:, 3] > 0,
        "near": np.abs(info[:, 4]) <= 8,
        "polar_near": (info[:, 1] == 0) & (np.abs(info[:, 4]) <= 8),
        "at_end": info[:, 5] >= -8,
    }.items():
        if not mask.any():
            continue
        summary[key] = {
            "samples": int(mask.sum()),
            "phrases": len(np.unique(info[mask, 0])),
            "mae": {
                k: np.round(
                    np.mean(np.abs(v[mask] - y[mask]), axis=0).astype(float), 5
                ).tolist()
                for k, v in m.items()
            },
        }
    return summary


def run(a):
    if not a.cache.is_file():
        a.cache.parent.mkdir(parents=True, exist_ok=True)
        cache_tracks(a.cache, tracks(a.base, a.root))
    with np.load(a.cache, allow_pickle=False) as f:
        data = dict(f)
    verify(data, a.root)
    keep, overlap = independent(data["text"], data["split"])
    records = list(observations(data))
    heads = {}
    metrics = {}
    for part in ("train", "valid", "direct"):
        x, y, info = map(
            np.vstack,
            zip(*[record[1:] for record in records if record[0] == part], strict=True),
        )
        if part == "train":
            if a.strict:
                mask = keep[info[:, 0].astype(int)]
                x, y, info = x[mask], y[mask], info[mask]
            for name, weight in (
                ("mean", np.ones(len(x))),
                ("balanced", 1.0 + 1.3 * info[:, 3]),
                ("biased", 1.0 + 3.0 * info[:, 3]),
                ("rise", 0.08 + 0.92 * info[:, 3]),
            ):
                heads[name] = fit(x, y, weight)
        metrics[part] = evaluate(x, y, info, heads)
        print(part, metrics[part]["all"], metrics[part].get("upward"), flush=True)
    result = {
        "source": SOURCE,
        "manifest": digest(a.root / "cl15/report.json"),
        "readout_tracks": hashlib.sha256(data["q"].tobytes()).hexdigest(),
        "reference_tracks": hashlib.sha256(data["truth"].tobytes()).hexdigest(),
        "seed": SEED,
        "utterances": dict(Counter(data["split"].tolist())),
        "clause_overlap": {**overlap, "excluded": bool(a.strict)},
        "columns": ["relative pitch in semitones", "relative level in dB"],
        "clock_ms": 512 / 24,
        "ridge": 230,
        "iterations": 6,
        "matrices": {
            k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in heads.items()
        },
        "matrix_shape": list(heads["mean"].shape),
        "splits": metrics,
    }
    save(a.out, result)
    if a.weights:
        np.savez(a.weights, **heads)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument("--strict", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.out is None:
        a.out = Path(
            "reports/voice_lift_strict.json"
            if a.strict
            else "reports/voice_lift_fit.json"
        )
    run(a)


if __name__ == "__main__":
    main()
