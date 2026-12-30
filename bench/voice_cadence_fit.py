"""Learn relative final-phrase register and level on aligned cl15 tracks.

Generate predictions on the reference letter clock, then pair the two
contours only where both tracks are strongly voiced. Never train on a direct
take or a cl15 validation text. The small matrix lives in Python to avoid
adding another weight file or an inference dependency to the client.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from bench.voice_clock import ROOT, digest, entries
from bench.voice_final_fit import SEED
from bench.voice_links import save
from bench.voice_links_fit import prediction
from shira.mel_cadence import COEFFICIENTS, features, landing, register
from shira.mel_emphasis import SOURCE
from shira.mel_profile import STYLES
from shira.mel_sampler import DesktopVoice


def sources(root):
    return json.loads((root / "cl15/report.json").read_text(encoding="utf-8"))["shards"]


def selected(root):
    rng = np.random.default_rng(SEED)
    for group, part, style, row in entries(root, sources(root)):
        t = row["stress"]
        direct = group == "direct"
        if not direct:
            if row["alignment"] < 0.72 or row["cer"] > 0.04 or not 15 <= len(t) <= 112:
                continue
            if part == "train" and rng.random() > 0.38:
                continue
        yield (
            "direct" if direct else part,
            part,
            style if style in STYLES else "neutral",
            row,
        )


def tracks(base, root):
    import torch

    from scripts.speech_shards import restore
    from shira.intonation import basis, hints

    torch.set_num_threads(1)
    voice = DesktopVoice(base, threads=1)
    voice.fast_cpu = False
    if voice.identity != SOURCE or not voice.clusters:
        raise ValueError("requires cl15 with matching voice profiles")
    table = basis("cpu")
    for split, _, style, row in selected(root):
        raw = restore(row["mel"])
        n = len(raw)
        d = row["dur"].astype("i4")
        if n != d.sum():
            continue
        raw = np.pad(raw, ((0, n % 2), (0, 0)), mode="edge")
        y = torch.from_numpy(raw)[None]
        truth = hints((y + 2) * 0.5, torch.ones((*y.shape[:2], 1)), table)[0].numpy()
        q = prediction(voice, style, row["stress"], d)
        if q.shape == truth.shape:
            yield split, row["stress"], style, d, q, truth


def cache_tracks(path, rows):
    items = list(rows)
    cut = np.cumsum([0] + [len(e[4]) for e in items])
    clock = np.cumsum([0] + [len(e[3]) for e in items])
    np.savez(
        path,
        split=[e[0] for e in items],
        text=[e[1] for e in items],
        style=[e[2] for e in items],
        clock=clock,
        cut=cut,
        d=np.concatenate([e[3] for e in items]).astype("i2"),
        q=np.vstack([e[4] for e in items]),
        truth=np.vstack([e[5] for e in items]),
    )


def examples(data):
    for i, split in enumerate(data["split"]):
        a, b = data["cut"][i : i + 2]
        yield split, data["text"][i], data["q"][a:b], data["truth"][a:b]


def verify(data, root):
    """Check split assignments, text, style and clock before using any cache."""
    selected_takes = {}
    for split, part, style, row in selected(root):
        k = (split, row["stress"], style)
        if k in selected_takes:
            raise ValueError("duplicate training key")
        selected_takes[k] = (part, row["dur"].astype("i2"))
    original = []
    partition = {}
    for i, (split, text, q, y) in enumerate(examples(data)):
        k = (split, text, data["style"][i])
        if k not in selected_takes:
            raise ValueError("unverified text or split")
        part, d = selected_takes.pop(k)
        a, b = data["clock"][i : i + 2]
        if (
            not np.array_equal(d, data["d"][a:b])
            or q.shape != y.shape
            or q.shape != ((int(d.sum()) + 1) // 2, 4)
        ):
            raise ValueError("unverified alignment")
        name = "".join(c for c in text if c.isalpha()).replace("ё", "е")
        if partition.setdefault(name, split) != split:
            raise ValueError("a text occurs in multiple splits")
        original.append(part)
    if selected_takes:
        raise ValueError("incomplete track cache")
    return original


def batch(data, original, part):
    rows = []
    tags = []
    applied = []
    for i, (split, text, q, y) in enumerate(examples(data)):
        if split != part or not text.endswith((".", "!")):
            continue
        predicted = register(q)
        actual = register(y)
        if predicted is None or actual is None:
            continue
        f, db, body, gain, _, k, _, tail = predicted
        r, level, p, b, rw, *_ = actual
        keep = tail & (rw > 0.62)
        if keep.sum() < 4:
            continue
        plain = text.replace("+", "")
        x = features(q, plain, predicted)
        target = np.column_stack([(r - p) - (f - body), (level - b) - (db - gain)])
        rows.append(np.column_stack([x[keep], target[keep]]))
        correction = landing(q, plain)
        delivered = (
            np.zeros_like(target) if correction is None else np.column_stack(correction)
        )
        applied.append(delivered[keep])
        tags.append(
            np.column_stack(
                [
                    f[keep],
                    (f - body)[keep],
                    k[keep],
                    np.full(keep.sum(), i),
                    np.full(keep.sum(), original[i] == "valid"),
                ]
            )
        )
    data = np.vstack(rows).astype(float)
    return data[:, :-2], data[:, -2:], np.vstack(tags), np.vstack(applied)


def fit(x, y):
    """Eight rounds of Huber IRLS. One robust scale per target."""
    model = np.zeros((x.shape[1], 2))
    for _ in range(8):
        for j, threshold in enumerate((1.6, 2.5)):
            err = y[:, j] - x @ model[:, j]
            weight = np.minimum(1.0, threshold / np.maximum(0.01, np.abs(err)))
            m = x.T * weight
            model[:, j] = np.linalg.solve(m @ x + np.eye(len(model)) * 600, m @ y[:, j])
    return model.astype("f")


def evaluate(x, y, tags, applied, model):
    pred = x @ model
    result = {}

    def mae(matrix):
        return np.round(np.mean(np.abs(matrix), axis=0), 5).tolist()

    groups = {
        "all": tags[:, 2] < 0,
        "low": (tags[:, 0] < -5) & (tags[:, 1] < -6),
        "high": tags[:, 1] > -2,
        "last_10": tags[:, 2] >= -10,
        "gated": np.max(np.abs(applied), axis=1) > 0.01,
        "unseen_by_base": tags[:, 4] > 0,
    }
    for name, keep in groups.items():
        if not keep.any():
            continue
        result[name] = {
            "samples": int(keep.sum()),
            "phrases": len(np.unique(tags[keep, 3])),
            "original_mae": mae(y[keep]),
            "linear_mae": mae((y - pred)[keep]),
            "limited_mae": mae((y - applied)[keep]),
        }
    return result


def run(args):
    if args.cache.suffix != ".npz":
        raise ValueError("expected an .npz cache")
    if not args.cache.exists():
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        cache_tracks(args.cache, tracks(args.base, args.root))
    with np.load(args.cache, allow_pickle=False) as z:
        data = dict(z)
    original = verify(data, args.root)
    learned = None
    metrics = {}
    for part in ("train", "valid", "direct"):
        x, y, tags, applied = batch(data, original, part)
        if part == "train":
            learned = fit(x, y)
        metrics[part] = evaluate(x, y, tags, applied, learned)
    result = {
        "source": SOURCE,
        "manifest": digest(args.root / "cl15/report.json"),
        "readout_tracks": hashlib.sha256(data["q"].tobytes()).hexdigest(),
        "reference_tracks": hashlib.sha256(data["truth"].tobytes()).hexdigest(),
        "seed": SEED,
        "source_utterances": dict(Counter(data["split"].tolist())),
        "columns": ["relative pitch in semitones", "relative level in dB"],
        "aligned_step_ms": 512 / 24,
        "iterations": 8,
        "huber": [1.6, 2.5],
        "ridge": 600,
        "matrix_shape": list(learned.shape),
        "max_abs_difference_installed": float(np.max(np.abs(learned - COEFFICIENTS))),
        "splits": metrics,
    }
    save(args.out, result)
    if args.matrix:
        np.save(args.matrix, learned)
    print(result["max_abs_difference_installed"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--matrix", type=Path)
    p.add_argument("--out", type=Path, default=Path("reports/voice_cadence_fit.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
