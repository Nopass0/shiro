"""Regression suite for the extra memo route. Leaves the new notes test unopened."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench.reader_protocol import evaluate, novel
from bench.span_data import parts
from bench.span_eval import crossed
from bench.span_events import make
from bench.span_office import generate
from shira.doc_reader import DocumentReader
from shira.semantic import Meaning


def main(opts):
    reader = DocumentReader(opts.base, opts.models, Meaning(opts.base))
    sets = {
        "old": novel(),
        "office": generate("dev", 500),
        "events": make(405, dev=True),
    }
    data = parts(opts.raw)[1]
    sets.update(tydi=data, crossed=crossed(data))
    out = {}
    for tag, rows in sets.items():
        out[tag] = evaluate(reader, rows)
        print(
            tag,
            out[tag]["counts"],
            out[tag]["p50_p95_ms"],
            out[tag]["routes"],
            flush=True,
        )
        if tag == "old" and opts.samples:
            for row in rows:
                result = reader.predict(row.question, row.context)
                if result:
                    print(
                        result.path,
                        row.question,
                        result.quote(row.context),
                        row.expected(),
                        flush=True,
                    )
    opts.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--raw", type=Path, default=Path("data/raw/tydi"))
    p.add_argument("--samples", action="store_true")
    main(p.parse_args())
