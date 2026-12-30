"""Diagnostics on generated examples and on the first, already opened note set."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench.reader_protocol import novel
from bench.short_notes import generate
from bench.span_data import overlap
from shira.span_reader import Reader


@dataclass(frozen=True)
class Prediction:
    answerable: bool
    guess: str
    exact: int
    f1: float
    score: float
    margin: float
    boundary: float
    certainty: float


def predict(reader, row):
    hit = reader.predict(row.question, row.context)
    a = hit.quote(row.context) if hit else ""
    exact, f1 = overlap(a, row.expected())
    return Prediction(
        bool(row.answers),
        a,
        int(exact and bool(a)),
        f1 if row.answers else 0.0,
        hit.score if hit else -1000.0,
        hit.margin if hit else 0.0,
        hit.boundary if hit else 0.0,
        hit.certainty if hit else -20.0,
    )


def scores(rows, mask):
    n = sum(r.answerable for r in rows)
    sel = [r for r, keep in zip(rows, mask, strict=True) if keep]
    good = sum(r.exact for r in sel)
    err = sum(not r.answerable for r in sel)
    return {
        "positive": n,
        "exact": good,
        "wrong": len(sel) - err - good,
        "skipped": n - len(sel) + err,
        "negative": len(rows) - n,
        "false": err,
        "exact_selected": round(good / max(1, len(sel)), 4),
        "F1_selected": round(sum(r.f1 for r in sel) / max(1, len(sel)), 4),
    }


def evaluate(model, base, rows, output=False):
    model = Reader(base, model)
    pred = [predict(model, row) for row in rows]
    if output:
        for e, p in zip(rows, pred):
            print(
                e.question,
                e.expected(),
                p.guess,
                *(round(f, 1) for f in (p.score, p.margin, p.boundary, p.certainty)),
                sep="\t",
            )
    data = {}
    for t in [-100, -3, 0, 1, 2, 3, 4, 6, 8, 10]:
        data[str(t)] = scores(pred, [p.score > t for p in pred])
    acts = np.array([[p.score, p.margin, p.boundary] for p in pred])
    for score, margin, bound in (
        (0, 1, 1),
        (0, 3, 2),
        (2, 4, 3),
        (1, 2, 1.5),
        (1, 5, 1.5),
        (1, 6, 3),
    ):
        data[f"{score}_{margin}_{bound}"] = scores(
            pred, (acts > [score, margin, bound]).all(axis=1)
        )
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--samples", action="store_true")
    a = p.parse_args()
    results = {}
    for name, ds in [("old", novel()), ("synthetic", generate(810, True))]:
        trials = evaluate(a.model, a.base, ds, a.samples and name == "old")
        print(name, trials["0"], flush=True)
        results[name] = trials
    (a.model / "memo.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf8"
    )
