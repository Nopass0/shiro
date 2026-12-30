"""Can a reduced-rank readout replace the extra cl15 text pass?

Targets are the changes in the final word produced by three alternative
text contexts, never the acoustic recording. All three share the same
original prompt and delivery controls. Reservoir sampling uses private
speech text. Return aggregate residuals on withheld text and direct takes.
This is a training experiment only and no checkpoint is needed at runtime.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np

from bench.voice_clock import ROOT, digest, entries
from bench.voice_links import save
from shira import mel_final as mf
from shira import mel_stream as ms
from shira.mel import delivery_code
from shira.mel_emphasis import SOURCE
from shira.mel_profile import STYLES
from shira.mel_rhythm import alternative
from shira.mel_sampler import DesktopVoice, interpretation

SEED = 817433
# Three-context teacher and a single reference for direct distillation.
SUFFIX = (" +или уйт+и.", " на стол+е.", " со мн+ой.")
Q = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.62, 0.22, 0.16)]
WIDTH = 256


def reservoir(root):
    rng = np.random.default_rng(SEED)
    groups = ("direct", "valid", "train")
    quota = {"train": 2400, "valid": 380, "direct": 350}
    rows = {k: [] for k in groups}
    seen = Counter()
    shards = json.loads((root / "cl15/report.json").read_text())["shards"]
    for group, part, style, row in entries(root, shards):
        t = row["stress"]
        if row["alignment"] < 0.72 or row["cer"] > 0.04 or len(t) < 16:
            continue
        candidates = []
        for hit in re.finditer(r"[а-яё] ([+а-яё]+)(?=[ .!?,])", t):
            stop = hit.end()
            if not 14 < stop <= 104:
                continue
            word = hit[1]
            plain = word.replace("+", "")
            if (
                not 4 <= len(plain) <= 15
                or word.count("+") + word.count("ё") != 1
                or sum(ch in mf.VOWELS for ch in plain) < 2
            ):
                continue
            if plain in mf._PROTECTED:
                continue
            if len(t[:stop].replace("+", "")) < len(plain) + 5:
                continue
            candidates.append((t[:stop], word))
        if not candidates:
            continue
        item = candidates[int(rng.integers(len(candidates)))]
        item = (
            item[0] + ("!" if t.endswith("!") else "."),
            item[1],
            style if style in STYLES else "neutral",
        )
        key = "direct" if group == "direct" else part
        seen[key] += 1
        if len(rows[key]) < quota[key]:
            rows[key].append(item)
        else:
            i = int(rng.integers(seen[key]))
            if i < quota[key]:
                rows[key][i] = item
    print("pool", dict(seen), flush=True)
    return rows, dict(seen)


def inputs(text, word, x, start):
    p = text.replace("+", "")
    count = len(p)
    n = len(word.replace("+", ""))
    idx = np.arange(start, count - 1)
    i = count - 1 - n
    offset = count - 2 - idx
    edge = idx - i
    # Internal distance feature has a stable scale for rare long words.
    centre = x[0, idx]
    right = x[0, idx + 1]
    left = x[0, np.maximum(0, idx - 1)]
    last = x[0, -1][None].repeat(len(idx), axis=0)
    # Neighbor vectors share the same normalization and right-edge scale.
    decay = np.exp(-offset / 3.0).astype("f")[:, None]
    pos = np.eye(16, dtype="f")[np.minimum(offset, 15)]
    near = np.eye(8, dtype="f")[np.clip(edge + 3, 0, 7)]
    return np.concatenate(
        [
            centre,
            0.60 * right,
            0.35 * left,
            0.45 * last,
            0.85 * centre * decay,
            5 * pos,
            2 * near,
        ],
        axis=1,
    )


def risk(word, x):
    n = len(word.replace("+", ""))
    i = x.shape[1] - 1 - n
    idx = np.arange(i - 4, x.shape[1] - 1, dtype="f")
    return np.sqrt(0.15 + 0.85 * mf.ramp((idx - i + 4) / 5))


def target(voice, s, t, w):
    c = voice.profile.controls(s, interpretation(s, 0, None)[1])
    c[1] *= 0.78
    style = np.r_[c, delivery_code(s, 0.6 if s == "playful" else 1.0)][None]
    enc = voice.synth.enc
    x, y = alternative(t, style, enc)
    x, y = voice.dialogue.encode(t, style, enc, x, y)
    x, y = ms.connect(t, style, enc, x, y)
    x, y = ms.internal(t, style, enc, x, y)
    x = voice.diction.encode(t, style, enc, x)
    x = voice.word_release.encode(t, x)
    x = voice.clusters.encode(t, x)
    start = x.shape[1] - 1 - len(w.replace("+", "")) - 4
    a = inputs(t, w, x, start)
    cues = []
    for suffix in SUFFIX:
        z, _ = alternative(t[:-1] + suffix, style, enc)
        cues.append(z[:, start : x.shape[1] - 1][0] - x[0, start:-1])
    weighted = risk(w, x)[:, None]
    return a * weighted, np.concatenate(cues, axis=1) * weighted


def extract(voice, rows):
    products = None
    n = 0
    cache = []
    start = process_time()
    for j, (t, w, s) in enumerate(rows):
        a, b = target(voice, s, t, w)
        n += len(a)
        cache.append(np.column_stack((a, b)))
        if (j + 1) % 72 == 0 or j + 1 == len(rows):
            x = np.vstack(cache).astype(np.float64)
            shard = x.T @ x
            if products is None:
                products = shard
            else:
                products += shard
            cache.clear()
        if (j + 1) % 300 == 0:
            print("extract", j + 1, n, round(process_time() - start, 2), flush=True)
    return n, products


def matrices(p, mixture):
    n = p.shape[0] - WIDTH * len(SUFFIX)
    m = np.concatenate([a * np.eye(WIDTH) for a in mixture], axis=0)
    return p[:n, :n], p[:n, n:] @ m, m.T @ p[n:, n:] @ m


def measure(block, w):
    aa, ab, bb = block
    base = np.trace(bb)
    mse = np.trace(bb + w.T @ aa @ w - 2 * w.T @ ab)
    return round(float(1 - mse / base), 5)


RANKS = (4, 12, 24, 48, 96, 256)


def fit(blocks, folder=None):
    """Return relative squared error removed at each rank.

    Minimize ||Y-XW||²+λ||W||² under rank(W)≤r. The rank-constrained
    minimizer is W₀UUᵀ. W₀ solves the ridge equations. U consists of
    the leading r eigenvectors of W₀ᵀ(XᵀX+λI)W₀. The objective differs
    by a constant from squared Frobenius distance in whitened coordinates.
    Record unregularized error on each split. The baseline is zero residual.
    """
    from scipy.linalg import eigh, solve

    scores = {}
    for k, weights in enumerate(Q):
        parts = {p: matrices(g, weights) for p, (_, g) in blocks.items()}
        count = blocks["train"][0]
        aa, ab, _ = parts["train"]
        reg = aa + np.eye(len(aa)) * count * 0.005
        w = solve(reg, ab, assume_a="pos", check_finite=False)
        _, basis = eigh(w.T @ reg @ w, check_finite=False)
        basis = basis[:, ::-1]
        results = {}
        for size in RANKS:
            u = basis[:, :size]
            a = (w @ u).astype("f")
            b = u.T.astype("f")
            results[str(size)] = {
                p: measure(parts[p], a @ b) for p in ("train", "valid", "direct")
            }
            if folder and size in (12, 24, 48, 96):
                np.savez(
                    folder / f"context{k}-{size}.npz",
                    encoder=a.astype("e"),
                    decoder=b.astype("e"),
                )
        scores[str(k)] = {"mixture": weights, "scores": results}
    return scores


def run(root, base, folder):
    if folder is not None:
        folder.mkdir(exist_ok=True, parents=True)
    voice = DesktopVoice(base, threads=1, pacing=False, final_clock=False)
    if voice.identity != SOURCE or not voice.clusters:
        raise ValueError("requires calibrated cl15")
    pool, seen = reservoir(root)
    blocks = {tag: extract(voice, rows) for tag, rows in pool.items()}
    return {
        "source": voice.identity,
        "text": digest(base / "mel" / "text.onnx"),
        "manifest": digest(root / "cl15/report.json"),
        "sample_seed": SEED,
        "input_dim": blocks["train"][1].shape[0] - WIDTH * len(SUFFIX),
        "output_dim": WIDTH,
        "reservoir": seen,
        "examples": {tag: len(rows) for tag, rows in pool.items()},
        "letters": {tag: n for tag, (n, _) in blocks.items()},
        "relative_squared_error_removed_before_fp16": fit(blocks, folder),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--source", type=Path, default=ROOT)
    cli.add_argument("--out", type=Path, default=Path("reports/voice_context_fit.json"))
    cli.add_argument("--work", type=Path, help="Store optional FP16 readouts here")
    a = cli.parse_args()
    save(a.out, run(a.source, a.base, a.work))


if __name__ == "__main__":
    main()
