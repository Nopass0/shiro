"""Second, independent short-note challenge. Do not use this file for training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from bench.reader_protocol import evaluate, reader_hashes
from bench.span_data import Example, digest
from shira.doc_reader import DocumentReader
from shira.semantic import Meaning

SEALED = "957f1b1f7cba95584d02be96993d3d8bc19a9fefd7a443dff1cf308e453abaff"
CHALLENGE = Path("data/notes_held.jsonl")


def validate(src):
    if digest(src) != SEALED:
        raise ValueError("changed held-out notes")
    data = []
    for line in src.splitlines():
        row = json.loads(line)
        q, c, a = (row[k] for k in ("question", "context", "answer"))
        if not c or not q or len(c) > 1536 or len(q) > 320:
            raise ValueError("invalid short note")
        if a and c.count(a) != 1:
            raise ValueError("required exactly one reference")
        answers = ((c.index(a), c.index(a) + len(a)),) if a else ()
        data.append(Example(row["group"], digest(c), q, c, answers))
    if (
        any(
            len({getattr(e, k) for e in data}) != 108
            for k in ("key", "context", "question")
        )
        or sum(bool(e.answers) for e in data) != 72
        or len(data) != 108
    ):
        raise ValueError("expected 72 questions and 36 absent answers")
    return data


def main(args):
    files = [
        *sorted(args.models.glob("reader_*")),
        *sorted(Path("shira").glob("*reader*.py")),
        *sorted(Path("shira").glob("memo_*.py")),
        *[
            Path("shira") / (key + ".py")
            for key in ("record_scope", "span_confidence", "semantic", "reply_match")
        ],
        Path("bench/reader_protocol.py"),
        Path("bench/span_data.py"),
    ]
    manifest = {
        "data": SEALED,
        "code": digest(Path(__file__).read_text("utf8")),
        "weights": reader_hashes(args.models),
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
            if p.is_file()
        },
    }
    record = args.out / "frozen.json"
    if args.freeze:
        args.out.mkdir(parents=True, exist_ok=True)
        with record.open("x", encoding="utf8") as f:
            json.dump(manifest, f, indent=2)
            f.write("\n")
        return
    if json.loads(record.read_text("utf8")) != manifest:
        raise ValueError("reader differs from frozen revision")
    data = validate(CHALLENGE.read_text("utf8"))
    model = DocumentReader(args.base, args.models, Meaning(args.base))
    metrics = evaluate(model, data)
    with (args.out / "result.json").open("x", encoding="utf8") as f:
        json.dump({**manifest, "measurements": metrics}, f, indent=2)
        f.write("\n")
    print(metrics["counts"], metrics["p50_p95_ms"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--freeze", action="store_true")
    main(p.parse_args())
