"""Calibrate feedback on locally written stories, a dev grammar and TyDi train/dev.

The coefficients do not see a token from either of the handwritten challenges.
Evaluate each additional checkpoint on the same fixed development folds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench.memo_pairs import pairs
from bench.short_notes import generate
from bench.span_calibrate import fit
from bench.span_data import Example, digest, overlap, parts
from bench.span_eval import crossed
from shira.doc_reader import PROSE
from shira.memo_reader import CHECK, acceptable, factors, usable
from shira.span_reader import Reader

PRACTICE = Path("data/memo_support.tsv")
FOLDS = 5
DOMAINS = ("twins", "new", "written", "article")


def supported(path=PRACTICE):
    keys = set()
    for i, line in enumerate(path.read_text("utf8").splitlines()):
        if line.startswith("#"):
            continue
        text, q, a, r, b, s = line.split("\t")
        assert text not in keys
        keys.add(text)
        for question, ref in [(q, a), (r, b), (s, None)]:
            if ref:
                assert ref.strip() and text.count(ref) == 1
                p = text.index(ref)
                ans = ((p, p + len(ref)),)
            else:
                ans = ()
            yield Example(f"hand-{i}", digest(text), question, text, ans)


def examples(raw):
    for idx, pair in enumerate(pairs(500, seed=981, dev=True)):
        for item in pair:
            yield 0, idx % FOLDS, item
    for j, item in enumerate(generate(1150, seed=58453, dev=True)):
        yield 1, j % FOLDS, item
    for item in supported():
        yield 2, int(item.document[:8], 16) % FOLDS, item
    _, dev = parts(raw)
    for item in dev + crossed(dev):
        if len(item.context) <= 450:
            yield 3, int(item.document[:8], 16) % FOLDS, item


def teacher(base, models, data, cache):
    from shira.span_reader import Evidence

    identity = digest(
        hashlib.sha256((models / PROSE).read_bytes()).hexdigest()
        + "\n"
        + "\n".join(x.question + " " + x.document for _, _, x in data)
    )
    f = cache / ("prior-" + identity[:16] + ".json")
    if f.exists():
        store = json.loads(f.read_text())
        if store["hash"] != identity or len(store["values"]) != len(data):
            raise ValueError("stale prior")
        return [Evidence(*x) if x else None for x in store["values"]]
    prior = Reader(base, models, filename=PROSE)
    result = [prior.predict(x.question, x.context) for _, _, x in data]
    serialized = [
        (e.begin, e.end, e.score, e.margin, e.boundary, e.certainty) if e else None
        for e in result
    ]
    f.write_text(json.dumps({"hash": identity, "values": serialized}))
    return result


def capture(args):
    out = args.model / "confidence.npz"
    data = list(examples(args.raw))
    prior = teacher(args.base, args.models, data, args.raw)
    reader = Reader(args.base, args.model)
    x = []
    meta = []
    for i, ((domain, fold, row), alt) in enumerate(zip(data, prior, strict=True)):
        q, c = row.question, row.context
        now = time.perf_counter()
        hit = reader.predict(q, c)
        ms = round((time.perf_counter() - now) * 1000, 4)
        picked = bool(hit and acceptable(q, c) and usable(q, c, hit))
        correct = overlap(hit.quote(c), row.expected())[0] if hit and row.answers else 0
        meta.append(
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
        x.append(factors(q, c, hit, alt) if hit else np.zeros(81, np.float32))
        if i % 1000 == 0:
            print(i, "examples", flush=True)
    np.savez_compressed(out, x=np.asarray(x), m=np.asarray(meta))


def stats(m, keep):
    yes = m[:, 2] > 0
    correct = m[:, 3] > 0
    exact = int((keep & correct).sum())
    return {
        "n": len(yes),
        "positive": int(yes.sum()),
        "exact": exact,
        "wrong": int((keep & yes & ~correct).sum()),
        "false": int((keep & ~yes).sum()),
        "precision": round(exact / max(int(keep.sum()), 1), 4),
        "recall": round(exact / max(int(yes.sum()), 1), 4),
    }


def summarize(m, keep):
    return {
        name: stats(m[m[:, 0] == i], keep[m[:, 0] == i])
        for i, name in enumerate(DOMAINS)
    }


def learn(args):
    with np.load(args.model / "confidence.npz", allow_pickle=False) as z:
        x, m = z["x"].astype(float), z["m"]
    y = m[:, 3]
    allowed = m[:, 4] > 0
    short = getattr(args, "narrative", False)
    if short:
        from shira.memo_scope import narrative

        rows = list(examples(args.raw))
        if len(rows) != len(x):
            raise ValueError("calibration data changed")
        allowed &= np.asarray([narrative(e.question, e.context) for _, _, e in rows])

    def reg(rows):
        # Raise the contribution of free-text hand annotations and avoid
        # overweighting generated substitutions of the same question.
        chosen = np.repeat(np.arange(len(x)), 1 + 4 * (m[:, 0] == 2))
        chosen = chosen[rows[chosen]]
        return fit(x[chosen], y[chosen], ridge=48.0)

    score = np.zeros(len(x), np.float64)
    for f in range(FOLDS):
        train = m[:, 1] != f
        beta = reg(train)
        score[~train] = x[~train] @ beta[:-1] + beta[-1]
    options = []
    grid = {}
    for val in np.arange(0.0, 4.01, 0.125):
        cand = allowed & (score >= val)
        s = summarize(m, cand)
        grid[str(val)] = s
        episodes = s["new"]
        pairs_d = s["twins"]
        natural = s["written"]
        prose = s["article"]
        if (
            (
                not short
                or pairs_d["false"] <= 20
                and natural["false"] <= 1
                and natural["precision"] >= 0.90
            )
            and episodes["precision"] >= 0.86
            and pairs_d["precision"] >= 0.86
            and natural["precision"] >= 0.80
            and natural["exact"] >= 9
            and prose["precision"] >= 0.68
            and prose["false"] <= 6
        ):
            options.append(
                (
                    natural["exact"]
                    - 3 * (natural["wrong"] + natural["false"])
                    + 15 * episodes["recall"]
                    + 10 * pairs_d["recall"],
                    float(val),
                )
            )
    if not options:
        # Never treat a failed calibration check as sufficient for automatic use.
        print("no feasible threshold")
        cut = 2.0
    else:
        cut = max(options)[1]
    weights = reg(np.ones(len(x), bool)).astype(np.float32)
    np.savez_compressed(args.model / CHECK, beta=weights, cut=cut)
    positive = m[:, 5] > 0
    record = {
        "weights": hashlib.sha256((args.model / "span.onnx").read_bytes()).hexdigest(),
        "check": hashlib.sha256((args.model / CHECK).read_bytes()).hexdigest(),
        "inputs": hashlib.sha256(PRACTICE.read_bytes()).hexdigest(),
        "threshold": cut,
        "narrative": short,
        "feasible": len(options),
        "p50_p95_ms": np.percentile(m[:, 6], [50, 95]).round(3).tolist(),
        "folds": FOLDS,
        "base": summarize(m, positive),
        "guard": summarize(m, positive & allowed),
        "selected": grid[str(cut)],
        "grid": grid,
    }
    (args.model / "calibration.json").write_text(json.dumps(record, indent=2) + "\n")
    print(record["weights"], cut, flush=True)
    print(record["selected"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--raw", type=Path, default=Path("data/raw/tydi"))
    p.add_argument("--refit", action="store_true")
    p.add_argument("--narrative", action="store_true")
    args = p.parse_args()
    if not args.refit:
        capture(args)
    learn(args)
