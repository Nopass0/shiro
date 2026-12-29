"""Development-only causal check. Measure both true and conflicting watches per clip."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.vocal_frames import ESC, Data
from bench.vocal_gate import CODE, read
from scripts.get_noise import NAMES
from scripts.get_noise import ROOT as NOISE
from shira.events import features, primary
from shira.sound_tags import Tags


def cached_streams(tags, data):
    # Current and rolling windows are available by causal prefix reduction over
    # the last 1..4 frames. Only branches visited by the controller get used.
    rows = []
    meta = []

    def stream(clip, c, g):
        z = np.zeros_like(clip)
        for i in range(len(clip)):
            z[i] = np.mean(clip[max(0, i - 3) : i + 1], axis=0)
        meta.append((g, c, len(clip)))
        rows.append(np.stack([clip, z], axis=1))

    for i in np.flatnonzero(data.source == 0):
        stream(
            data.samples[data.starts[i] : data.starts[i] + data.count[i]].astype("f"),
            data.labels[i],
            0,
        )
    with np.load("data/cache/streamed.npz", allow_pickle=False) as z:
        table = z["rows"]
        x = z["x"]
    for fold, c, lo, hi in table:
        if fold == 4:
            stream(x[lo:hi, 1:], ESC[c], 1 if c != 10 else 2)
    for name in NAMES[1]:
        with np.load(NOISE / (name + ".npz"), allow_pickle=False) as z:
            stream(z["data"].astype("f"), 16, 3)
    x = np.concatenate(rows).reshape(-1, 1545)
    base = read(Path("models/events.npz"))
    pred = []
    for block in np.array_split(x, 1 + len(x) // 256):
        f = features(block[:, :521], block[:, 521:])
        p = tags.posterior(f)
        for v, u, s in zip(block, f, p, strict=True):
            y = v[:521]
            c = primary(y, u, base)
            row = tags.proposal(y, s, c)
            k = CODE[c[0]]
            t = -1 if row is None else row[0]
            near = 0 if k < 0 else s[k]
            support = row is not None and tags.accept(row, tags.rule)
            pred.append(
                [
                    int(k),
                    c[1],
                    t,
                    s.max(),
                    near,
                    int(support),
                    s.argmax(),
                    int(c[0] in {0, 1, 2, 3, 4, 5, 12, 63, 65}),
                ]
            )
    return np.array(meta, dtype=np.int32), np.array(pred, dtype="f").reshape(-1, 2, 8)


def score(meta, rows, params):
    # Index zero in each channel is the current window, index one pooled.
    groups, label, lens = meta.T
    idx = np.repeat(np.arange(len(label)), lens)
    expected = label[idx]
    channel = groups[idx]
    old, op, check, cp, likelihood, admit, priority, voice = rows.transpose(2, 0, 1)
    direct = (admit > 0.5) & ((old != check) | (op < cp))
    k = np.where(direct, check, old)
    p = np.where(direct, cp, op)

    def apply(prev, pp, other, po, case):
        return np.where(case, other, prev), np.where(case, po, pp)

    x = k[:, 0]
    conf = p[:, 0]
    candidate = (voice[:, 0] < 0.5) & (conf < 0.35) & (voice[:, 1] < 0.5)
    other = (p[:, 1] > conf) & candidate & (k[:, 1] != 15) & (k[:, 0] != 15)
    x, conf = apply(x, conf, k[:, 1], p[:, 1], other)
    low, force, strong, history = params
    if low > 0:
        # Caution applies only to the six overlapping human subtags and to
        # weak custom environmental predictions with competing support.
        drop = (
            (x >= 0)
            & (x < 6)
            & (priority[:, 0] != x)
            & (x != k[:, 1])
            & (likelihood[:, 0] < low)
        )
        conf = np.where(drop & (conf < force), np.minimum(conf, 0.17), conf)
    if history:
        vocal = x < 6
        conflict = (x >= 0) & (x < 15) & (priority[:, 1] != x) & (check[:, 1] != x)
        uncertain = conf < force
        demote = conflict & uncertain & vocal
        conf = np.where(demote, np.minimum(conf, 0.19), conf)
    if strong:
        likely = (
            (check[:, 1] >= 0)
            & (check[:, 1] < 6)
            & (admit[:, 1] > 0.5)
            & (cp[:, 1] >= strong)
        )
        allow = (
            (check[:, 0] == check[:, 1])
            & (cp[:, 0] >= 0.32)
            & (k[:, 0] != 15)
            & (x != check[:, 1])
            & (conf < 0.90)
        )
        x, conf = apply(x, conf, check[:, 1], cp[:, 1], likely & allow)
    match = x == expected
    seen = (conf >= 0.38) & (x >= 0) & (x < 15)
    truth = seen & match
    wrong = seen & ~match
    good = np.bincount(idx[truth], minlength=len(label)) > 0
    bad = np.bincount(idx[wrong], minlength=len(label)) > 0
    initial = np.flatnonzero(np.r_[True, idx[1:] != idx[:-1]])
    peak = np.maximum.reduceat(np.where(seen, conf, -1.0), initial)
    first = np.minimum.reduceat(
        np.where(seen & (conf == peak[idx]), np.arange(len(idx)), len(idx)), initial
    )
    best = np.r_[match, False][first]
    out = []
    for i in range(4):
        g = groups == i
        q = channel == i
        out.append(
            tuple(
                int(v)
                for v in (
                    best[g].sum(),
                    good[g].sum(),
                    bad[g].sum(),
                    truth[q].sum(),
                    wrong[q].sum(),
                )
            )
        )
    return out


def main(weights, out):
    data = Data()
    tag = Tags(read(weights))
    meta, rows = cached_streams(tag, data.view(1))
    results = []
    from itertools import product

    for p in product(
        [0, 0.03, 0.1, 0.25], [0.60, 0.80, 0.94, 1.01], [0, 0.68, 0.84], [False, True]
    ):
        r = score(meta, rows, p)
        a, b, c, d = r
        quality = (a[0] + 0.6 * a[1] - 0.84 * a[2] - 0.065 * a[4] + 0.05 * a[3]) / 1827
        quality += (b[0] + 0.2 * b[1] - 0.4 * b[2] - 0.04 * b[4]) / 260
        quality -= 4 * c[4] / 886 + 3 * d[4] / 2805
        results.append({"config": p, "counts": r, "score": round(quality, 6)})
    print("base", results[0], flush=True)
    ranked = sorted(results, key=lambda x: -x["score"])
    print(*ranked[:3], sep="\n")
    out.write_text(
        json.dumps({"first": results[0], "variants": ranked}, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    main(a.weights, a.out)
