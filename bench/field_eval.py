"""Dev-only ablations. Keep all out-of-domain cases and report coverage."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from bench.span_data import overlap
from bench.span_events import make
from bench.span_office import generate
from shira.field_reader import Fields, proposals, question, select
from shira.record_scope import project, without_entity
from shira.semantic import Meaning
from shira.span_reader import Reader

CUTS = {
    "loose": (-3.0, -4.0, 0.0, False),
    "near": (0.0, 0.0, 0.0, False),
    "medium": (0.5, 0.5, 1.0, False),
    "default": (1.0, 1.0, 1.0, False),
    "strict": (2.0, 2.0, 2.0, False),
    "joint": (0.0, 0.0, 1.0, True),
}


def evaluate(fields, reader, rows, verbose=False):
    counts = {s: Counter() for s in [*CUTS, "reader", "fields_alone"]}
    latency = []
    for row in rows:
        q, doc = row.question, row.context
        start = time.perf_counter()
        reg = project(q, doc)
        pred, raw, opts = None, [], []
        if reg:
            q = without_entity(q) if reg.explicit else q
            doc = reg.slice(doc)
            pred = reader.predict(q, doc)
            opts = proposals(fields, q, doc, pred)
            raw = proposals(fields, q, doc, None)
            latency.append((time.perf_counter() - start) * 1000)
        for mode, record in counts.items():
            if mode == "reader":
                item = pred if pred and pred.score >= 6 and pred.margin >= 0.5 else None
            elif mode == "fields_alone":
                item = select(raw)
            else:
                a, b, c, d = CUTS[mode]
                item = select(opts, qmin=a, lmin=b, gap=c, require_span=d)
            value = item.quote(doc) if item else ""
            match = bool(value) and bool(overlap(value, row.expected())[0])
            if match:
                code = "exact"
            elif value:
                code = "wrong" if row.answers else "false"
            else:
                code = "miss" if row.answers else "abstain"
            record[code] += 1
            if verbose and mode == "default" and code in ("wrong", "false", "miss"):
                print(
                    code,
                    question(q),
                    value,
                    "expected",
                    row.expected(),
                    [
                        (
                            u.key,
                            u.tag,
                            u.evidence.quote(doc),
                            np.round(u.logits[:3], 1).tolist(),
                        )
                        for u in opts[:2]
                    ],
                    flush=True,
                )
    return {
        "metrics": dict(counts),
        "twice_ms": np.round(np.percentile(latency, [50, 95]), 3).tolist(),
    }


def main(args):
    fields = Fields(args.out, Meaning(args.base))
    reader = Reader(args.base, args.reader)
    report = {}
    for name, rows in [
        ("office", generate("dev", 500)),
        ("events", make(405, dev=True)),
    ]:
        body = evaluate(fields, reader, rows, args.verbose)
        report[name] = body
        print(name, body["metrics"], body["twice_ms"], flush=True)
    (args.out / args.file).write_text(json.dumps(report, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("reader", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--file", default="study.json")
    p.add_argument("--verbose", action="store_true")
    main(p.parse_args())
