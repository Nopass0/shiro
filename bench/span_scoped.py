"""Train and evaluate the reader on one explicitly named record at a time."""

from __future__ import annotations

from dataclasses import replace

from shira.record_scope import project, without_entity


def crop(item):
    r = project(item.question, item.context)
    if not r:
        return None
    if not r.explicit:
        return item
    spans = tuple(
        (a - r.start, b - r.start)
        for a, b in item.answers
        if r.start <= a < b <= r.stop
    )
    if item.answers and not spans:
        raise ValueError("annotation crossed scoped boundary")
    return replace(
        item,
        context=r.slice(item.context),
        answers=spans,
        question=without_entity(item.question),
    )


def focus(rows):
    return [v for item in rows if (v := crop(item)) is not None]


class Isolated:
    def __init__(self, reader):
        self.reader = reader

    def predict(self, query, context):
        from shira.record_scope import scoped

        return scoped(self.reader, query, context)


def study(args):
    import hashlib
    import json
    from dataclasses import asdict

    from bench.span_eval import run, summarize, tune
    from bench.span_office import generate
    from shira.span_reader import MODEL, Reader

    root = args.models
    reader = Isolated(Reader(args.base, root))
    digest = hashlib.sha256((root / MODEL).read_bytes()).hexdigest()
    if args.test:
        selected = json.loads((root / "isolated-dev.json").read_text("utf8"))
        if selected["sha256"] != digest:
            raise ValueError("weights changed since development")
        cut = selected["cut"]
    split = "transfer" if args.test else "dev"
    rows = generate(split, 500)
    result = run(reader, rows)
    if not args.test:
        cut = tune(result, 0.80, 0.03)
    table = summarize(result, cut)
    breakdown = {
        kind: summarize(result[i::5], cut)
        for i, kind in enumerate(
            (
                "field_missing",
                "project_missing",
                "other_question",
                "positive1",
                "positive2",
            )
        )
    }
    out = {
        "sha256": digest,
        "cut": cut,
        "split": split,
        "all": table,
        "breakdown": breakdown,
    }
    (root / f"isolated-{split}.json").write_text(
        json.dumps(out, indent=2) + "\n", "utf8"
    )
    (root / f"isolated-{split}-rows.json").write_text(
        json.dumps([asdict(r) for r in result], indent=2) + "\n", "utf8"
    )
    print(digest, cut, table)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--test", action="store_true")
    study(p.parse_args())
