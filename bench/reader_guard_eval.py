"""Independent assessment after model selection, including missing exact sources.

Capture an unguarded reader_io binary from commit 54dd969 and the current
reader_io binary. Never train on XQuAD or pass the annotations to the reader.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from pathlib import Path

from bench import reader, reader_io
from bench.reader_values_report import exact, quality

ROOT = Path("runs/reader/guard")
REV = "51adfef1c1287aab1d2d91b5bead9bcfb9c68583"
URL = f"https://huggingface.co/datasets/google/xquad/resolve/{REV}/xquad.ru/validation-00000-of-00001.parquet"
CHECK = "90034e23fcdf29dbfc589951a160240cbf8e82afcb10995cfaf7e4ea98d10232"


def load_validation(path, deny):
    from urllib.request import urlopen

    import pyarrow.parquet as pq

    if not path.exists():
        with urlopen(URL, timeout=45) as r:
            body = r.read(1024 * 1024 + 1)
        if len(body) > 1024 * 1024:
            raise ValueError("unexpected XQuAD file size")
        path.write_bytes(body)
    if reader.digest(path) != CHECK:
        raise ValueError("XQuAD checksum changed")
    rows = pq.read_table(path, use_threads=False).to_pylist()
    assert len(rows) == 1190
    fields = ("context", "question")
    blocked = {k: {reader.normalize(a[k]) for a in deny} for k in fields}
    keep = []
    for r in rows:
        if all(reader.normalize(r[k]) not in blocked[k] for k in fields):
            for k in fields:
                r[k] = " ".join(r[k].split())
            keep.append(r)
    return keep


def inputs(base, rows, collection, absent):
    base.mkdir(parents=True, exist_ok=True)
    corpus = list(dict.fromkeys(r["context"] for r in collection))
    random.Random(reader.SEED).shuffle(corpus)
    ids = {text: i for i, text in enumerate(corpus)}
    labels = [(ids.get(r["context"], -1), r["question"]) for r in rows]
    assert all((d == -1) == absent for d, _ in labels)
    source = base / "data.txt"
    source.write_bytes(("".join(f"{r}\n" for r in corpus)).encode())
    qs = base / "questions.tsv"
    qs.write_bytes(("".join(f"{d}\t{q}\n" for d, q in labels)).encode())
    return source, qs


def measure(driver, source, questions, rows, base):
    base.mkdir(parents=True, exist_ok=True)
    results = base / "retrieval.tsv"
    spans = base / "focus.tsv"
    answers = base / "facts.tsv"
    with results.open("wb") as f:
        subprocess.run(
            [driver, source, questions, str(len(rows)), "fast", spans, answers],
            stdout=f,
            check=True,
        )
    buf = source.read_bytes()
    chunks = buf.splitlines(keepends=True)
    start = []
    pos = 0
    for s in chunks:
        start.append(pos)
        pos += len(s)
    header, samples = reader_io.read(results)
    assert len(samples) == len(rows) and header["bytes"] == pos
    marks = {}
    wrong_doc = 0
    for row in answers.read_text(encoding="utf8").splitlines():
        n, r, d, k, _, value = row.split("\t")
        if int(r) > 0:
            continue
        i, j, p = map(int, (n, d, k))
        assert i not in marks and samples[i]["top"][0] == j
        l = len(value.encode())
        assert (
            start[j] <= p < p + l <= start[j] + len(chunks[j])
            and buf[p : p + l].decode() == value
        )
        same = j == samples[i]["target"]
        wrong_doc += int(not same)
        marks[i] = same and exact(value, rows[i]["answers"]["text"])
    return (
        {
            "rows": len(chunks),
            "top_document_correct": sum(r["target"] in r["top"][:1] for r in samples),
            "time_ms": reader_io.stats([r["ms"] for r in samples]),
            "wrong_row": wrong_doc,
            "first": quality([marks.get(i) for i in range(len(rows))]),
        },
        marks,
        spans.read_bytes(),
    )


def run(args):
    meta = json.loads(Path("reports/reader_judge_train.json").read_bytes())
    assert reader.digest(Path("models/reader-judge.bin")) == meta["digest"]
    report = {"weights": meta["digest"], "source": URL, "xquad_sha256": CHECK}
    fit, dev, test = reader.load()
    xquad = load_validation(args.base / "ru.parquet", fit + dev + test)
    main = fit + dev + test
    for name, qs, db, absent in [
        ("tydi", test, main, False),
        ("tydi_without_source", test, fit + dev, True),
        ("xquad", xquad, main + xquad, False),
        ("xquad_without_source", xquad, main, True),
    ]:
        folder = args.base / name
        source, prompts = inputs(folder, qs, db, absent)
        orig, all_values, spans = measure(
            args.before, source, prompts, qs, folder / "old"
        )
        new, accepted, spans_after = measure(
            args.after, source, prompts, qs, folder / "new"
        )
        assert spans == spans_after and accepted.items() <= all_values.items()
        report[name] = {"before": orig, "after": new, "identical_quotations": True}
        print(name, orig["first"], new["first"], flush=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--before", type=Path, default=Path("runs/reader/io3"))
    p.add_argument("--after", type=Path, default=Path("runs/reader/io4"))
    p.add_argument("--base", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("reports/reader_judge.json"))
    run(p.parse_args())
