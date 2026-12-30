"""Fit a verification pass by combining two short-note checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench.memo_fit import examples, learn, teacher
from bench.span_data import overlap
from shira.memo_context import echo
from shira.memo_reader import acceptable, factors, usable
from shira.memo_scope import anchored, attach, initial
from shira.semantic import Meaning
from shira.span_reader import Reader


def build(opts):
    one, two = opts.first, opts.second
    path = opts.model
    path.mkdir(parents=True, exist_ok=True)
    joint = path / "confidence.npz"
    data = list(examples(opts.raw))
    prose = teacher(opts.base, opts.models, data, opts.raw)
    net = Meaning(opts.base)
    main = Reader(opts.base, one)
    extra = Reader(opts.base, two)
    x = []
    m = []
    for i, ((domain, fold, row), regular) in enumerate(zip(data, prose, strict=True)):
        q, c = row.question, row.context
        now = time.perf_counter()
        hit = main.predict(q, c)
        if hit:
            alt = extra.predict(q, c)
            context = echo(q, c, hit, alt, net)
            x.append(np.concatenate([factors(q, c, hit, regular), context]))
        else:
            x.append(np.zeros(140, np.float32))
        ms = round((time.perf_counter() - now) * 1000, 4)
        if opts.scoped:
            hit = attach(q, c, hit)
        picked = bool(
            hit
            and acceptable(q, c)
            and usable(q, c, hit)
            and (not opts.scoped or initial(q, c) and anchored(q, c, hit))
        )
        correct = overlap(hit.quote(c), row.expected())[0] if hit and row.answers else 0
        m.append(
            (
                domain,
                fold,
                int(bool(row.answers)),
                int(correct),
                int(picked),
                hit.score if hit else -500,
                ms,
            )
        )
        if i % 500 == 0:
            print(i, flush=True)
    np.savez_compressed(joint, x=np.asarray(x), m=np.asarray(m))
    runs = []
    for source, name in [(one, "span.onnx"), (two, "review.onnx")]:
        model = (source / "span.onnx").read_bytes()
        (path / name).write_bytes(model)
        runs.append(hashlib.sha256(model).hexdigest())
    (path / "inputs.json").write_text(json.dumps(runs) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--raw", type=Path, default=Path("data/raw/tydi"))
    p.add_argument("--scoped", action="store_true")
    p.add_argument("--narrative", action="store_true")
    a = p.parse_args()
    build(a)
    learn(a)
