"""Freeze per-run rankings and evaluate on one unseen voice without fitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench.point_speech_data import HOME
from bench.point_speech_fit import get, metrics
from shira.point_speech import PointSpeech, choose


def report(root, dest, weight):
    chosen = json.loads((root / "twins/fit.json").read_text())
    assert not chosen["partial"]
    assert chosen["train"]["observations"] == 1130
    assert chosen["dev"]["observations"] == 290
    fit = root / "twins" / (chosen["chosen"] + ".npz")
    assert fit.read_bytes() == weight.read_bytes()
    net = PointSpeech(weight)
    data = {
        **chosen,
        "weight": hashlib.sha256(weight.read_bytes()).hexdigest(),
        "bytes": weight.stat().st_size,
        "parameters": sum(
            v.size for k, v in net.state.items() if k.endswith(("weight", "bias"))
        ),
        "selection": "dev correct - 6 * wrong - 12 * false. Ties by loss.",
        "scores": {},
    }
    combined = []
    for part in ("dev", "test", "new", "held"):
        if part == "held":
            rows = combined
            meta = {}
        else:
            rows, meta = get(root, part, paired=True)
            if part != "dev":
                combined.extend(rows)
        times = []
        ix = []
        for r in rows:
            t = time.thread_time_ns()
            value = choose(r["a"], net.state, net.threshold)
            times.append((time.thread_time_ns() - t) / 1e6)
            ix.append(value[0] if value else -1)
        literal = [r["direct"] for r in rows]
        groups = sorted({r[k] for r in rows for k in ("group", "cue")})
        summary = {
            typ: {
                (group or "all"): metrics(rows, values, group)
                for group in [None, *groups]
            }
            for typ, values in (
                ("literal", literal),
                ("ctc", [r["ctc"] for r in rows]),
                ("learned", ix),
            )
        }
        compare = [0, 0]
        for r, d, z in zip(rows, literal, ix, strict=True):
            if r["target"] < 0:
                continue
            if r["target"] == z and r["target"] != d:
                compare[0] += 1
            if r["target"] != z and r["target"] == d:
                compare[1] += 1
        data["scores"][part] = {
            "source": meta,
            "results": summary,
            "rescued": compare[0],
            "lost": compare[1],
            "choose_ms": np.percentile(times, [50, 95, 99, 100]).round(5).tolist(),
        }
        print(part, {k: v["all"] for k, v in summary.items()}, compare, flush=True)
    dest.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HOME)
    p.add_argument("--dest", type=Path, default=Path("reports/point_speech_twins.json"))
    p.add_argument("--weights", type=Path, default=Path("models/point_speech.npz"))
    a = p.parse_args()
    report(a.root, a.dest, a.weights)
