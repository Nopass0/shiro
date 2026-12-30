"""Single-query CPU measurements for a frozen text reader and its abstention rule."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from bench.span_data import Example, dataset, normalized, overlap, parts
from bench.span_office import generate
from shira.span_reader import MODEL, Reader


def crossed(rows):
    """Hard *proxy* for unrelated questions. Both sides are from the same split.
    Omit known answers and the original page. Prefer the same starter and
    topical overlap among a fixed set of alternate questions.
    """
    out = []
    queries = [normalized(item.question) for item in rows]
    for i, row in enumerate(rows):
        choices = []
        reference = queries[i]
        text = " " + " ".join(normalized(row.context)) + " "
        indexes = set(reference)
        for j, other in enumerate(rows):
            if (
                row.document == other.document
                or row.context == other.context
                or not queries[j]
                or not reference
                or queries[j] == reference
            ):
                continue
            shared = len(indexes.intersection(queries[j]))
            score = 2 * int(reference[0] == queries[j][0]) + 2 * shared / max(
                1, len(indexes) + len(queries[j])
            )
            if len(choices) >= 24 and score < choices[-1][0]:
                continue
            if any(
                " " + " ".join(normalized(ref)) + " " in text
                for ref in other.expected()
            ):
                continue
            choices.append((score, -((i - j) % len(rows)), j))
            if len(choices) > 24:
                choices.sort(reverse=True)
                choices.pop()
        if choices:
            j = max(choices)[-1]
            out.append(
                Example(
                    "swap-" + row.key, row.document, rows[j].question, row.context, ()
                )
            )
    return out


@dataclass(frozen=True)
class Prediction:
    positive: bool
    evaluated: bool
    exact: int
    f1: float
    score: float
    margin: float
    ms: float
    characters: int


def run(reader, dataset, verbose=False):
    results = []
    for sample in dataset:
        begin = time.perf_counter()
        pred = reader.predict(sample.question, sample.context)
        elapsed = (time.perf_counter() - begin) * 1000
        answer = pred.quote(sample.context) if pred else ""
        exact, f1 = overlap(answer, sample.expected())
        results.append(
            Prediction(
                bool(sample.answers),
                bool(pred),
                exact,
                f1,
                round(pred.score, 6) if pred else -1e6,
                round(pred.margin, 6) if pred else -1e6,
                round(elapsed, 4),
                len(sample.context),
            )
        )
        if verbose and pred and pred.score >= 4 and not exact:
            print(
                "miss",
                sample.key,
                round(pred.score, 2),
                round(pred.margin, 2),
                answer[:60],
                sample.expected()[:2],
                flush=True,
            )
    return results


def measure(data, minimum=-1e5, margin=-1e5):
    positive = sum(p.positive for p in data)
    choice = [
        p for p in data if p.evaluated and p.score >= minimum and p.margin >= margin
    ]
    include = [p for p in choice if p.positive]
    return {
        "answers_available": positive,
        "unanswerable": len(data) - positive,
        "selected": len(choice),
        "exact": sum(p.exact for p in include),
        "wrong_span": sum(1 - p.exact for p in include),
        "unrelated_answered": len(choice) - len(include),
        "positive_coverage": round(len(include) / max(positive, 1), 5),
        "precision_exact": round(
            sum(p.exact for p in include) / max(len(choice), 1), 5
        ),
        "precision_f1": round(sum(p.f1 for p in include) / max(len(choice), 1), 5),
        "recall_exact": round(sum(p.exact for p in include) / max(positive, 1), 5),
        "recall_f1": round(sum(p.f1 for p in include) / max(positive, 1), 5),
    }


def tune(data, target, false_rate):
    """Maximize usable exact answers subject to the specified empirical error limits."""
    if not 0 < target <= 1 or not 0 <= false_rate < 1:
        raise ValueError("target")
    choices = []
    for threshold in range(-8, 31):
        for gap in [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12]:
            row = measure(data, threshold, gap)
            unrelated = row["unanswerable"]
            if (
                row["precision_exact"] >= target
                and row["unrelated_answered"] <= math.floor(unrelated * false_rate)
                and row["exact"] >= 12
            ):
                choices.append(
                    (
                        (row["exact"], row["precision_exact"], -gap, -threshold),
                        threshold,
                        gap,
                    )
                )
    return max(choices)[1:] if choices else None


def summarize(data, rule=None):
    times = [p.ms for p in data if p.evaluated]
    out = {
        "examples": len(data),
        "missing": sum(not p.evaluated for p in data),
        "too_long": sum(p.characters > 1536 for p in data),
        "p50_p95_ms": np.round(np.percentile(times, [50, 95]), 3).tolist()
        if times
        else [],
        "raw": measure(data),
        "at_zero": measure(data, 0),
    }
    if rule is not None:
        out["selective"] = measure(data, *rule)
    return out


def suite(args):
    folder = args.models
    digest = hashlib.sha256((folder / MODEL).read_bytes()).hexdigest()
    if args.test:
        if args.limit:
            raise ValueError("no subsampling the reserved evaluation")
        dev = json.loads((folder / "development.json").read_text("utf8"))
        if digest != dev["sha256"]:
            raise ValueError("changed model")
        rule = dev["cut"]
        data = dataset(args.raw, "validation")
    else:
        rule = None
        data = parts(args.raw)[1]
    if args.limit:
        data = data[: args.limit]
    inputs = {
        "tydi": data,
        "crossed": crossed(data),
        "work": generate(
            "transfer" if args.test else "dev", min(500, args.limit or 500)
        ),
    }
    t0 = time.perf_counter()
    reader = Reader(args.base, folder)
    init = (time.perf_counter() - t0) * 1000
    series = {}
    for key, rows in inputs.items():
        series[key] = run(reader, rows, args.verbose)
        print(key, len(rows), summarize(series[key])["raw"], flush=True)
    if not args.test:
        rule = tune(
            series["tydi"] + series["crossed"] + series["work"],
            args.target,
            args.false_rate,
        )
    report = {
        "sha256": digest,
        "threads": 1,
        "warmup_ms": round(init, 3),
        "cut": rule,
        "target": args.target if not args.test else dev["target"],
        "false_rate": args.false_rate if not args.test else dev["false_rate"],
        "test": args.test,
        "limit": args.limit,
        "metrics": {key: summarize(samples, rule) for key, samples in series.items()},
    }
    print(
        "rule",
        rule,
        "overall",
        measure([p for group in series.values() for p in group], *rule)
        if rule
        else None,
    )
    stem = "evaluation" if args.test else "small" if args.limit else "development"
    (folder / (stem + ".json")).write_text(json.dumps(report, indent=2) + "\n", "utf8")
    (folder / (stem + "-rows.json")).write_text(
        json.dumps({key: [asdict(p) for p in items] for key, items in series.items()})
        + "\n",
        "utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("--raw", type=Path, default=Path("data/raw/tydi"))
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--test", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--target", type=float, default=0.80)
    p.add_argument("--false-rate", type=float, default=0.03)
    suite(p.parse_args())
