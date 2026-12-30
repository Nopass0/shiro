"""Reproducible Russian subset of the Apache-2.0 TyDi QA secondary task (GoldP)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from shira.span_reader import windows

BASE = "https://huggingface.co/datasets/google-research-datasets/tydiqa/resolve/da78f23f9119363459acbaf46bf89426ff26c259/secondary_task/"
PINS = {
    "train": "8139944554bcd89f6c4b167b93c9a63ec44a6d97b8caebe049061f78fcc0e786",
    "validation": "38760fbfc8fa4d0765026d56cfbb65a39231ad8cf5afef40f9c962a26bd3f94d",
}


@dataclass(frozen=True)
class Example:
    key: str
    document: str
    question: str
    context: str
    answers: tuple[tuple[int, int], ...]

    def expected(self):
        return [self.context[a:b] for a, b in self.answers]


def digest(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def dataset(path, split, download=False):
    import pyarrow.parquet as pq

    p = Path(path) / (split + ".parquet")
    if download:
        from scripts.get_vision import download as get

        get(BASE + split + "-00000-of-00001.parquet", p, PINS[split])
    if hashlib.sha256(p.read_bytes()).hexdigest() != PINS[split]:
        raise ValueError("unexpected data hash")
    out = []
    for batch in pq.ParquetFile(p).iter_batches(batch_size=1024, use_threads=False):
        for d in batch.to_pylist():
            if not d["id"].startswith("russian-"):
                continue
            context = d["context"]
            values = d["answers"]
            ranges = []
            for start, s in zip(values["answer_start"], values["text"], strict=True):
                if not s.strip():
                    continue
                if context[start : start + len(s)] != s:
                    # TyDi offsets sometimes point a few characters past the text.
                    # Use only a literal occurrence, choosing the closest labelled one.
                    hits = [m.start() for m in re.finditer(re.escape(s), context)]
                    if not hits:
                        continue
                    start = min(hits, key=lambda j: (abs(start - j), j))
                ranges.append(
                    (
                        int(start + len(s) - len(s.lstrip())),
                        int(start + len(s.rstrip())),
                    )
                )
            if not ranges:
                raise ValueError(f"{d['id']} has no viable target")
            out.append(
                Example(
                    d["id"],
                    digest(d["title"]),
                    d["question"],
                    context,
                    tuple(sorted(set(ranges))),
                )
            )
    return out


def parts(path, online=False):
    source = dataset(path, "train", online)
    train, dev = [], []
    for item in source:
        (dev if int(item.document[:8], 16) % 10 == 0 else train).append(item)
    return train, dev


def training(rows, tok, extras=True):
    results = []
    for entry in rows:
        candidates = windows(tok, entry.question, entry.context)
        targets = []
        misses = []
        for row in candidates:
            matched = row.targets(entry.answers)
            if matched:
                targets.append((row, matched[0]))
            elif not any(
                max(row.offsets[0][0], a) < min(row.offsets[-1][1], b)
                for a, b in entry.answers
            ):
                misses.append((row, (0, 0)))
        if targets:
            results.append(targets[int(digest(entry.key)[:8], 16) % len(targets)])
        if misses and (extras or not entry.answers):
            results.append(misses[0])
    return results


def normalized(s):
    return re.findall(r"[^\W_]+", s.casefold().replace("ё", "е").replace("\u0301", ""))


def overlap(answer, refs):
    from collections import Counter

    a = normalized(answer)

    def f(s):
        b = normalized(s)
        return (
            2 * sum((Counter(a) & Counter(b)).values()) / (len(a) + len(b))
            if a and b
            else float(not a and not b)
        )

    return (
        (int(any(a == normalized(s) for s in refs)), max(f(s) for s in refs))
        if refs
        else (int(not a), float(not a))
    )
