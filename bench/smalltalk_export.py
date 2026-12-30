"""Export the trained text head, masked decoder and compact semantic support."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from shira.affect import BINS, angular
from shira.smalltalk import TABLE, TAGS, Speaker, Thread, read_table
from shira.spoken_scope import scoped


def pack(
    root, net="unprojected", decoder="refine", cuts=(1.85, 3.55, 1.68, 0.27, 0.73)
):
    with np.load(root / "scope" / net / "intent.npz", allow_pickle=False) as f:
        p = dict(f)
    with np.load(root / decoder / "decoder.npz", allow_pickle=False) as f:
        p.update(f)
    p["calibration"] = np.array(cuts, np.float32)
    p["lines_sha"] = np.array(read_table(TABLE)[1])
    with np.load(root / "scope" / "encoded.npz", allow_pickle=False) as f:
        data = dict(f)
    cases = json.loads((root / "scope" / "cases.json").read_text())
    ids = []
    bounds = [0]
    lexemes = []
    for tag in TAGS[:-1]:
        ix = np.flatnonzero(
            (data["tags"] == tag)
            & (data["source"] == "own")
            & (data["split"] == "train")
        )
        ids.extend(ix)
        bounds.append(len(ids))
        coverage = np.zeros(BINS, np.uint8)
        for i in ix:
            coverage[scoped(cases[i][-1])] = 255
        lexemes.append(coverage)
    x = angular(data["semantic"][ids], p["center"])
    scale = np.max(abs(x), 1).clip(min=1e-6) / 127.0
    p.update(
        lexemes=np.stack(lexemes),
        bounds=np.array(bounds, np.int32),
        samples=np.rint(x / scale[:, None]).clip(-127, 127).astype(np.int8),
        sample_scale=scale,
    )
    return p, cases, data


def calibrate(root, dest):
    p, cases, data = pack(root)
    net = Speaker(p, None)
    stats = []
    for i, (split, source, t, q) in enumerate(cases):
        if split != "validation":
            continue
        prior = Thread(0, 0, 0) if t.startswith("@") or t == "skip" else Thread()
        guess = net.classify(q, data["semantic"][i])
        stats.append((q, t, source, prior, guess))
    for cut in np.arange(0.0, 5.1, 0.25):
        groups = np.zeros((3, 3), int)
        net.soft_gate[:] = [cut, cut, cut, 0.23, 0.64]
        for q, t, source, prior, g in stats:
            if not g:
                continue
            k = net.select(g, prior)
            if k is None:
                continue
            col = int(t.startswith("@")) if t != "skip" else 2
            row = 0 if TAGS[k] == t else 1 if source == "own" else 2
            groups[col, row] += 1
        print(round(cut, 3), groups.flatten().tolist())
    for q, t, source, prior, g in stats:
        if not g or (t == "skip" and source != "own"):
            continue
        evidence = g.gate * 0.35 + 0.15 * g.gap + 1.75 * g.score + 1.65 * g.lexical
        if (t == "skip" and evidence > 0.9 and g.probability > 0.20) or (
            t != "skip"
            and (
                evidence < 1.6
                or g.probability < 0.25
                or TAGS[g.tag] != t
                or g.lexical < 0.23
            )
        ):
            print(
                t,
                ">",
                TAGS[g.tag],
                round(evidence, 1),
                f"p{g.probability:.2f} g{g.gap:.2f} z{g.gate:.2f} lex{g.lexical:.2f} sem{g.score:.2f}",
                q[:68],
            )


def export(root, dest):
    p, _, _ = pack(root)
    Speaker(p, None)
    np.savez_compressed(dest, **p)
    print(str(dest), dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("runs/smalltalk"))
    ap.add_argument("--dest", type=Path, default=Path("models/smalltalk.npz"))
    ap.add_argument("--calibrate", action="store_true")
    opts = ap.parse_args()
    (calibrate if opts.calibrate else export)(opts.root, opts.dest)
