"""Closed acoustic hypotheses, character rescoring and paired error analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from shira.language import clean
from shira.letter_beam import AcousticLanguage, paths, text


def lines(folder, folds):
    for f in sorted(folder.glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            if int(z["fold"]) in folds:
                yield str(z["name"]), str(z["ref"]), str(z["baseline"]), z["rows"]


def score(lexicon, word):
    n = lexicon.get(word, 0)
    return min(5.0, math.log1p(n))


def features(root, model, count, folds, width, cutoff, lexical):
    results = []
    for i, (name, ref, baseline, raw) in enumerate(lines(root, folds)):
        if count > 0 and i >= count:
            break
        start = time.perf_counter()
        candidates = paths(raw, width=width, cutoff=cutoff)
        acoustic_ms = (time.perf_counter() - start) * 1000
        lm = model.evaluate([seq for seq, w in candidates])
        full_ms = (time.perf_counter() - start) * 1000

        def item(hyp, weight, prob, ref=ref, baseline=baseline):
            words = hyp.split()
            lex = sum(score(lexical, s) - 3 for s in words)
            return {
                "hyp": hyp,
                "am": weight,
                "lm": prob,
                "chars": len(hyp),
                "nwords": len(words),
                "lex": lex,
                "edits": Levenshtein.distance(ref.split(), words),
                "changes": Levenshtein.distance(baseline.split(), words),
                "dist": Levenshtein.distance(ref, hyp),
            }

        ys = [
            item(clean(text(seq)), w, float(log))
            for (seq, w), log in zip(candidates, lm)
        ]
        results.append(
            {
                "name": name,
                "ref": ref,
                "base": item(baseline, 0.0, 0.0),
                "candidates": ys,
                "search": acoustic_ms,
                "total": full_ms,
            }
        )
    return results


def choice(rows, cfg):
    alpha, length, words, lex, penalty = cfg

    def rank(x):
        return (
            x["am"]
            + alpha * (x["lm"] + length * x["chars"])
            + words * x["nwords"]
            + lex * x["lex"]
            - penalty * x["changes"]
        )

    return [max(r["candidates"], key=rank) for r in rows]


def metric(rows, select):
    errors = sum(x["edits"] for x in select)
    w = sum(len(r["ref"].split()) for r in rows)
    base = [r["base"] for r in rows]
    deltas = [x["edits"] - y["edits"] for x, y in zip(select, base)]
    return {
        "words": w,
        "errors": errors,
        "wer": round(errors / w, 5),
        "cer": round(
            sum(x["dist"] for x in select) / sum(len(r["ref"]) for r in rows), 6
        ),
        "better": sum(d < 0 for d in deltas),
        "worse": sum(d > 0 for d in deltas),
        "changed": sum(x["hyp"] != y["hyp"] for x, y in zip(select, base)),
        "improved_edits": -sum(min(d, 0) for d in deltas),
        "extra_edits": sum(max(d, 0) for d in deltas),
        "exact": sum(not x["edits"] for x in select),
    }


def run(a):
    from itertools import product

    vocab = Path(a.model).with_name("vocab.tsv")
    lexicon = (
        {
            s: int(n)
            for n, s in [
                line.split("\t")
                for line in vocab.read_text(encoding="utf8").splitlines()
            ]
        }
        if vocab.is_file() and a.lex
        else {}
    )
    model = AcousticLanguage(a.model)
    fs = [0, 1] if a.mode == "dev" else [2, 3, 4] if a.mode == "test" else range(5)
    rows = features(a.source, model, a.count, fs, a.width, a.cutoff, lexicon)
    orig = metric(rows, [r["base"] for r in rows])
    lower = metric(rows, [min(r["candidates"], key=lambda y: y["edits"]) for r in rows])
    ctc = metric(rows, choice(rows, (0, 0, 0, 0, 0)))
    out = {
        "mlp": hashlib.sha256(a.model.read_bytes()).hexdigest(),
        "width": a.width,
        "cutoff": a.cutoff,
        "split": a.mode,
        "n": len(rows),
        "greedy": orig,
        "beam": ctc,
        "oracle": lower,
        "ms": {
            k: [round(n, 3) for n in np.percentile([r[k] for r in rows], [50, 95])]
            for k in ["search", "total"]
        },
    }
    print("baseline", orig, "\nbeam", ctc, "\noracle", lower, flush=True)
    if a.mode == "dev":
        trials = []
        grid = product(
            [0, 0.08, 0.16, 0.24, 0.32, 0.4, 0.55, 0.7, 0.85, 1.0, 1.25],
            [0.0, 0.75, 1.5, 2.0, 2.5, 3.0],
            [-0.45, 0.0, 0.45],
            ([0.0, 0.08, 0.18, 0.28] if a.lex else [0.0]),
            [0.0, 0.25, 0.65],
        )
        for cfg in grid:
            u = metric(rows, choice(rows, cfg))
            trials.append((cfg, u))
        trials.sort(
            key=lambda k: (
                k[1]["errors"],
                k[1]["cer"],
                k[1]["worse"],
                sum(abs(c) for c in k[0]),
            )
        )
        out["first10"] = trials[:10]
        selected = trials[0][0]
    else:
        selected = a.config
    chosen = choice(rows, selected)
    out["selected"] = list(selected)
    out["result"] = metric(rows, chosen)
    print(out["ms"], out["selected"], out["result"], flush=True)
    if a.show:
        for r, y in zip(rows, chosen):
            if y["hyp"] != r["base"]["hyp"]:
                print(
                    y["edits"] - r["base"]["edits"],
                    r["name"],
                    r["ref"],
                    r["base"]["hyp"],
                    y["hyp"],
                    sep="\t",
                )
    out["clips"] = [
        {
            "file": r["name"],
            "ref_words": len(r["ref"].split()),
            "old": r["base"]["edits"],
            "new": y["edits"],
            "greedy": r["base"]["dist"],
            "cer_edits": y["dist"],
        }
        for r, y in zip(rows, chosen)
    ]
    if a.output:
        a.output.write_text(
            json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--model", type=Path, default=Path("runs/letters/chars.npz"))
    p.add_argument("--output", type=Path)
    p.add_argument("--mode", choices=["dev", "test", "prompts"], default="dev")
    p.add_argument("--width", type=int, default=10)
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--cutoff", type=float, default=7.0)
    p.add_argument("--config", type=float, nargs=5, default=(0.45, 1.6, 0.0, 0.0, 0.0))
    p.add_argument("--lex", action="store_true")
    p.add_argument("--show", action="store_true")
    run(p.parse_args())
