"""Audit the published Rust answer spans, with and without retrieval.

Question and text columns only go to the binary. Offsets are byte-checked against
the unmodified UTF-8 source and a span from a different row counts as an error
even if it happens to have the right value. Do not export source passages.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

from bench import reader_io as io
from bench import reader_span as span


def quality(values):
    n = len(values)
    good = sum(v is True for v in values)
    offers = sum(v is not None for v in values)
    return {
        "n": n,
        "answered": offers,
        "exact": good,
        "incorrect": offers - good,
        "abstained": n - offers,
        "precision": round(good / offers, 5) if offers else None,
        "recall_over_all": round(good / n, 5) if n else None,
    }


def exact(s, refs):
    v = span.normalize(s)
    return bool(v and v in {span.normalize(r) for r in refs})


def measure(items, binary, base, kind):
    questions = base / f"{kind}.tsv"
    output = base / f"{kind}.out"
    questions.write_bytes("".join(f"{q}\t{s}\n" for q, s, _, _ in items).encode())
    subprocess.run([binary, questions, output, "inspect"], check=True)
    scoring, timing = {}, []
    for line in output.read_text(encoding="utf8").splitlines():
        i, start, end, _, first, last, micros = line.split("\t")
        n, a, b, x, y = map(int, [i, start, end, first, last])
        assert 0 <= n < len(items) and n not in scoring
        _, s, refs, _ = items[n]
        buf = s.encode()
        assert 0 <= a < b <= len(buf)
        assert (x == y == 0) or (a <= x < y <= b)
        assert buf[a:b].decode()
        scoring[n] = exact(buf[x:y].decode(), refs) if y else None
        timing.append(float(micros))
    answers = [scoring.get(i) for i in range(len(items))]
    result = quality(answers)
    result["span_only_us"] = io.stats(timing)
    result["sentences"] = len(timing)
    result["absent_value"] = quality(
        [v for v, (_, _, refs, _) in zip(answers, items, strict=True) if not refs]
    )
    if kind != "articles":
        groups = defaultdict(list)
        for i, (_, _, _, label) in enumerate(items):
            groups[label].append(answers[i])
        result["tasks"] = {k: quality(v) for k, v in sorted(groups.items())}
        if kind == "contrasts":
            pair = list(zip(groups["now_pair"], groups["old_pair"], strict=True))
            result["pairs"] = {
                "count": len(pair),
                "both_exact": sum(a is True and b is True for a, b in pair),
                "any_wrong": sum(a is False or b is False for a, b in pair),
                "any_abstained": sum(a is None or b is None for a, b in pair),
            }
    return result


def end_to_end(held, root, base, io_binary):
    lines, q = root / "lines.txt", root / "queries.tsv"
    result = base / "all.tsv"
    facts = base / "quotes.tsv"
    focus = base / "focus.tsv"
    if io_binary:
        with result.open("wb") as out:
            subprocess.run(
                [io_binary, lines, q, str(len(held)), "fast", focus, facts],
                stdout=out,
                check=True,
            )
    text = lines.read_bytes()
    rows, origin, pos = text.splitlines(keepends=True), [], 0
    for s in rows:
        origin.append(pos)
        pos += len(s)
    index, samples = io.read(result)
    assert pos == index["bytes"] and len(rows) == index["lines"]
    assert len(samples) == len(held)
    for row, passage, inp in zip(
        samples, held, q.read_text(encoding="utf8").splitlines(), strict=True
    ):
        assert rows[row["target"]].decode().rstrip("\n") == passage["context"]
        assert inp.split("\t", 1) == [str(row["target"]), passage["question"]]
    marks, strong, same = {}, {}, {}
    for entry in facts.read_text(encoding="utf8").splitlines():
        n, rank, d, idx, flag, pred = entry.split("\t")
        i, j, doc, k = map(int, (n, rank, d, idx))
        assert samples[i]["top"][j] == doc and (i, j) not in marks
        length = len(pred.encode())
        assert origin[doc] <= k < k + length <= origin[doc] + len(rows[doc])
        assert text[k : k + length].decode() == pred
        answer = exact(pred, held[i]["answers"]["text"])
        same[i, j] = samples[i]["target"] == doc
        marks[i, j] = same[i, j] and answer
        if flag == "true":
            strong[i, j] = marks[i, j]
    result_set = range(len(samples))
    return {
        "io": io.tally(result),
        "sentence": io.spans_report(result, focus),
        "first_answer": quality([marks.get((i, 0)) for i in result_set]),
        "first_strong_sentence_answer": quality(
            [strong.get((i, 0)) for i in result_set]
        ),
        "first_wrong_row_offers": sum(j == 0 and not v for (_, j), v in same.items()),
        "first_five_exact": sum(
            any(marks.get((i, j)) for j in range(5)) for i in result_set
        ),
        "all_offers": quality(list(marks.values())),
        "byte_offsets_verified": len(marks),
    }


def run(args):
    stamp = json.loads(Path("reports/reader_span_train.json").read_bytes())
    assert stamp["winner"] == span.digest(Path("models/reader-span.bin"))
    args.base.mkdir(parents=True, exist_ok=True)
    held = span.load()[2]
    groups = [list(span.cases(held)), *span.data("test")]
    measurements = {
        k: measure(it, args.driver, args.base, k)
        for k, it in zip(span.GROUPS, groups, strict=True)
    }
    report = {
        "model_sha256": stamp["winner"],
        "params": span.N,
        "normalization": "lowercase, unstressed, yo=e, word and decimal tokens in order",
        "known_row": measurements,
        "whole_file": end_to_end(held, args.long, args.base, args.io_binary),
    }
    for k, v in measurements.items():
        print(k, v["exact"], v["incorrect"], v.get("pairs"))
    print("whole file", report["whole_file"]["first_answer"])
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=span.ROOT)
    p.add_argument("--driver", type=Path, default=Path("runs/reader/span"))
    p.add_argument(
        "--io-binary",
        type=Path,
        help="If omitted, read the previously captured timing files",
    )
    p.add_argument("--long", type=Path, default=Path("runs/reader/k6/long"))
    p.add_argument("--out", type=Path, default=Path("reports/reader_values.json"))
    run(p.parse_args())
