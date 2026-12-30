"""Training phrases and independent roots. Contains no held conversations."""

from __future__ import annotations

import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np

from shira.affect import lexical, masked
from shira.corpus import internet


def examples(path=Path("data/smalltalk.tsv")):
    for line in path.read_text("utf8").splitlines():
        if line and not line.startswith("#"):
            tag, a, b = line.split("\t")
            yield tag, a.split("|"), b.split("|")


def outside(seed=529):
    import pyarrow.parquet as pq

    for part in ("train", "validation"):
        items = (
            pq.read_table(f"data/raw/massive/{part}.parquet", columns=["utt"])
            .column("utt")
            .to_pylist()
        )
        Random(seed).shuffle(items)
        for item in items[: 2400 if part == "train" else 600]:
            yield part, "massive", item
    counts = Counter()
    for name, q, _ in internet(Path("data/raw")):
        if counts[name] >= 1150:
            continue
        if isinstance(q, str) and re.fullmatch(r"[а-яА-ЯёЁ .,?!:—-]{10,110}", q):
            counts[name] += 1
            yield "train" if counts[name] <= 900 else "validation", name, q
        if counts and len(counts) == 3 and min(counts.values()) >= 1150:
            break


def augment(src, kind, rng):
    # A fragment may follow voice detection and lack any punctuation.
    yield src
    if kind == "skip":
        for prefix in ("Широ ", "Слушай "):
            yield prefix + src
        return
    for p, q in (
        (("слушай", "ну", "так", "ой", "знаешь", "вообще"), ("", "вот", "сейчас", "")),
        (("широ", "широ скажи", "а", "и", "ну вот"), ("", "мне", "пожалуйста", "то")),
        (
            ("кажется", "что-то", "сегодня", "короче", "если честно"),
            ("", "уже", "сегодня", "сейчас"),
        ),
    ):
        yield f"{rng.choice(p)} {src} {rng.choice(q)}"
    words = src.split()
    if len(words) >= 4:
        words.pop(rng.randrange(1, len(words) - 1))
        yield " ".join(words)
    if len(src) >= 12:
        ix = rng.choice([i for i, ch in enumerate(src) if ch.isalpha()])
        yield src[:ix] + src[ix + 1 :]


def collect(extra=True):
    cases = []
    seen = set()

    def add(part, src, tag, raw):
        q = masked(raw)
        if len(q) < 2 or q in seen or not q:
            return
        seen.add(q)
        cases.append((part, src, tag, q))

    train = list(examples())
    if extra:
        for line in Path("data/smalltalk_contrast.tsv").read_text("utf8").splitlines():
            if line and not line.startswith("#"):
                tag, more = line.split("\t")
                train.append((tag, more.split("|"), []))
    for tag, _, dev in train:
        for text in dev:
            add("validation", "own", tag, text)
    for tag, a, _ in train:
        for text in a:
            add("train", "own", tag, text)
    rng = Random(987)
    for tag, a, _ in train:
        for text in a:
            for q in augment(text, tag, rng):
                add("train", "noisy", tag, q)
    for part, src, text in outside():
        add(part, src, "skip", text)
    return cases


def make(dest, base=Path(".local/models"), extra=True):
    from shira.semantic import Meaning

    dest.mkdir(exist_ok=True, parents=True)
    cases = collect(extra)
    print("counts", Counter((part, src) for part, src, *_ in cases), flush=True)
    digest = sha256(json.dumps(cases, ensure_ascii=False).encode()).hexdigest()
    engine = Meaning(base)
    indexes = sorted(range(len(cases)), key=lambda i: len(cases[i][-1]))
    hidden = np.zeros((len(cases), 312), np.float32)
    for start in range(0, len(cases), 48):
        batch = indexes[start : start + 48]
        hidden[batch] = engine.encode([cases[i][-1] for i in batch])
    # Sentences and raw tokens are never needed by the client.
    ids = [lexical(q) for *_, q in cases]
    table = np.full((len(cases), max(map(len, ids))), -1, dtype=np.int16)
    for row, values in zip(table, ids):
        row[: len(values)] = values
    np.savez(
        dest / "encoded.npz",
        split=np.array([p for p, *_ in cases]),
        source=np.array([s for _, s, *_ in cases]),
        tags=np.array([tag for _, _, tag, _ in cases]),
        semantic=hidden,
        lex=table,
        digest=digest,
    )
    (dest / "cases.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2), "utf8"
    )
    print(digest, hidden.shape, table.shape, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--base", action="store_true")
    args = p.parse_args()
    make(args.path, extra=not args.base)
