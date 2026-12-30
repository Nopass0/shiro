"""Classify positive, absent and duplicate symbol requests on rendered boards."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from bench.symbol_panels import COUNT, SOURCES, art, catalog, panel
from shira.glyph_dense import dense_candidates
from shira.glyphs import Glyphs
from shira.symbol import embeddings, geometry, requested, values


def stats(rows, threshold=0.8, gap=0.23, twins=0.55):
    votes = np.asarray(rows)
    n, hits, p, a, b, _, _, _, _, _ = votes.T
    offered = (p >= threshold) & (a > 0.25) & ((b <= twins) | (a - b >= gap))
    return {
        "hit": int((offered & (hits == 1)).sum()),
        "miss": int((offered & (n == 1) & (hits == 0)).sum()),
        "absent": int((offered & (n == 0)).sum()),
        "twin": int((offered & (n > 1)).sum()),
        "first": int(hits.sum()),
        "p": int((n == 1).sum()),
        "n": int((n == 0).sum()),
        "two": int((n > 1).sum()),
    }


def strong(net, s, label):
    if "bank" in net:
        from shira.symbol import picture

        matrix, ix = picture(s, label, net["bank"], net.get("table"))
    else:
        matrix, ix = embeddings(s, label, net.get("table"))
    p = s.pts[ix]
    j, _z, signal, backup = values(net, matrix, p)
    prob = float(1 / (1 + np.exp(-np.clip(net["calib"] @ signal, -30, 30))))
    mp = matrix[j]
    return p[j], (
        prob,
        float(mp[0]),
        backup,
        float(mp[13]),
        float(mp[14]),
        float(mp[16]),
        float(mp[7]),
        float(mp[20]),
    )


def simple(s, label):
    matrix, ix = embeddings(s, label)
    p = s.pts[ix]
    j = int(matrix[:, 0].argmax())
    backup = float(matrix[np.abs(p - p[j]).max(1) >= 10, 0].max(initial=0))
    mp = matrix[j]
    return p[j], (
        float(mp[0]),
        float(mp[0]),
        backup,
        float(mp[13]),
        float(mp[14]),
        float(mp[16]),
        float(mp[7]),
        float(mp[20]),
    )


def run(source, models, output):
    cv2.setNumThreads(1)
    engine = Glyphs(Path("models"))
    tiles = art(source)
    labels = catalog()
    nets = {"direct": {}}
    for path in models:
        with np.load(path, allow_pickle=False) as z:
            nets[path.stem] = {k: z[k] for k in z}
        if nets[path.stem]["w"].shape[0] >= 50:
            from shira.symbol import normalized_bank

            nets[path.stem]["bank"] = normalized_bank(
                np.load(path.parent.parent / "trial" / "bank.npy", allow_pickle=False)
            )
    records = {k: [] for k in nets}
    trace = []
    for i in range(COUNT):
        frame, pos = panel(tiles, source, i)
        st = time.process_time_ns()
        gs = dense_candidates(engine, frame, 180)
        s = geometry(gs, (frame.shape[1], frame.shape[0]))
        trace.append((time.process_time_ns() - st) * 1e-6)
        for label, targets in pos.items():
            req = labels[label][0]
            assert requested(req) == label
            for name, net in nets.items():
                (x, y), vote = strong(net, s, label) if net else simple(s, label)
                hit = bool(
                    len(targets) == 1
                    and targets[0][0] <= x < targets[0][2]
                    and targets[0][1] <= y < targets[0][3]
                )
                records[name].append([len(targets), int(hit), *vote])
    output.mkdir(parents=True, exist_ok=True)
    for name, data in records.items():
        np.save(output / (source + "-" + name + ".npy"), np.asarray(data, np.float32))
        print(source, name, stats(data))
    result = {
        "source": source,
        "frames": COUNT,
        "cpu_ms": [round(x, 3) for x in np.percentile(trace, [50, 95])],
        "models": {n: stats(rows) for n, rows in records.items()},
    }
    (output / (source + ".json")).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", choices=SOURCES)
    ap.add_argument("output", type=Path)
    ap.add_argument("models", nargs="*", type=Path)
    a = ap.parse_args()
    run(a.source, a.models, a.output)
