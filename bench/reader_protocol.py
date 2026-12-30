"""Frozen end-to-end quotation evaluation. Training and development live elsewhere."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from bench.span_data import Example, dataset, digest, overlap, parts
from bench.span_eval import crossed
from bench.span_events import make
from bench.span_office import generate
from shira.doc_reader import PROSE, RECORDS, DocumentReader
from shira.field_reader import FILE
from shira.semantic import Meaning
from shira.span_confidence import GATE

UNSEEN = Path("data/span_reader_unseen.jsonl")
UNSEEN_DIGEST = "e04aad46f1bcba3aaabd35684b1ae5b53fe0f2ca416986c4233460934018f908"


def reader_hashes(root):
    return {
        file: hashlib.sha256((root / file).read_bytes()).hexdigest()
        for file in [FILE, RECORDS, PROSE, GATE]
        if (root / file).is_file()
    }


def novel():
    src = UNSEEN.read_text("utf8")
    if digest(src) != UNSEEN_DIGEST:
        raise ValueError("edited test set")
    rows = []
    seen = set()
    for i, line in enumerate(src.splitlines()):
        item = json.loads(line)
        c, q, target = item["context"], item["question"], item["answer"]
        if target and c.count(target) == 0:
            raise ValueError("missing reference")
        if (c, q) in seen:
            raise ValueError("repeated test")
        seen.add((c, q))
        answers = tuple(
            (a, a + len(target))
            for a in range(len(c))
            if target and c.startswith(target, a)
        )
        rows.append(Example(str(i), digest(c), q, c, answers))
    if len(rows) != 75 or sum(bool(t.answers) for t in rows) != 50:
        raise ValueError("test cardinality")
    return rows


def evaluate(reader, data):
    by_route = Counter()
    counts = Counter()
    elapsed = []
    n_correct = 0
    fscore = 0
    outcomes = []
    for row in data:
        start = time.perf_counter()
        hit = reader.predict(row.question, row.context)
        ms = 1000 * (time.perf_counter() - start)
        elapsed.append(ms)
        by_route[hit.path if hit else "none"] += 1
        label = bool(row.answers)
        counts["answerable" if label else "negative"] += 1
        code = "miss" if label else "abstain"
        if hit:
            if not 0 <= hit.begin < hit.end <= len(row.context):
                raise AssertionError("bad quote offsets")
            raw = hit.quote(row.context)
            if not raw.strip() or raw != row.context[hit.begin : hit.end]:
                raise AssertionError("not literal")
            n_correct += int((hit.begin, hit.end) in row.answers)
            exact, f1 = overlap(raw, row.expected())
            fscore += f1 if label else 0
            code = ("exact" if exact else "wrong") if label else "false"
        counts[code] += 1
        outcomes.append(code)
    chosen = counts["exact"] + counts["wrong"] + counts["false"]
    return {
        "cases": len(data),
        "counts": dict(counts),
        "routes": dict(by_route),
        "literal_offsets": n_correct,
        "selected": chosen,
        "exact_per_answer": round(counts["exact"] / max(1, chosen), 5),
        "token_f1_per_answer": round(fscore / max(1, chosen), 5),
        "recall": round(counts["exact"] / max(1, counts["answerable"]), 5),
        "p50_p95_ms": np.percentile(elapsed, [50, 95]).round(3).tolist(),
        "outcome_hash": digest("\n".join(outcomes)),
    }


def main(args):
    hashes = reader_hashes(args.models)
    if args.test:
        dev = json.loads((args.out / "dev.json").read_text("utf8"))
        if dev["weights"] != hashes or dev["protocol"] != digest(
            Path(__file__).read_text("utf8")
        ):
            raise ValueError("reader changed after development")
        data = dataset(args.raw, "validation")
        tests = {"office": generate("transfer", 500), "independent": novel()}
    else:
        data = parts(args.raw)[1]
        tests = {"office": generate("dev", 500), "events": make(405, dev=True)}
    tests["tydi"] = data
    tests["crossed"] = crossed(data)
    reader = DocumentReader(args.base, args.models, Meaning(args.base))
    report = {
        "weights": hashes,
        "protocol": digest(Path(__file__).read_text("utf8")),
        "selection": "test" if args.test else "development",
        "data_hashes": {
            name: digest(
                "\n".join(digest(row.context + "\n" + row.question) for row in rows)
            )
            for name, rows in tests.items()
        },
        "corpus": {},
    }
    for key, rows in tests.items():
        r = evaluate(reader, rows)
        report["corpus"][key] = r
        print(key, r["counts"], r["literal_offsets"], r["p50_p95_ms"], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / ("test.json" if args.test else "dev.json")
    path.write_text(json.dumps(report, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--raw", type=Path, default=Path("data/raw/tydi"))
    p.add_argument("--test", action="store_true")
    main(p.parse_args())
