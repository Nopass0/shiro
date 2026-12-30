"""Build an optional lexical aid for dictated fields. Reads no contacts.

Lemmas and noun tags from OpenCorpora rev 417150, CC BY-SA 3.0.
https://opencorpora.org/   https://creativecommons.org/licenses/by-sa/3.0/
Keep a raw UTF-8 table and a complete rebuild script. No test rows as input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path


def build(dest, vocab, fields_only=False):
    import pymorphy3

    t = time.monotonic()
    data = pymorphy3.MorphAnalyzer().dictionary
    assert int(data.meta["source_revision"]) == 417150
    valid = re.compile("[а-яё]{2,22}")
    groups = {"Name": 0, "Geox": 1, "Surn": 2}
    words = [set() for _ in groups]
    tags = {}
    for p in range(len(data.paradigms)):
        for idx in range(len(data.paradigms[p]) // 3):
            tag = data.build_tag_info(p, idx)
            if (
                "nomn" not in tag
                or "NOUN" not in tag
                or "Abbr" in tag
                or ("plur" in tag and "Geox" not in tag)
            ):
                continue
            for k, i in groups.items():
                if k in tag:
                    tags[p, idx] = i
    print("tags", len(tags), flush=True)
    for word, key in data.words.iteritems():
        if key in tags and valid.fullmatch(word):
            words[tags[key]].add(word)
    token = json.loads(vocab.read_text(encoding="utf-8"))["model"]["vocab"]
    rows = []
    for i, ls in enumerate(words[:2] if fields_only else words):
        types = Counter()
        for word in sorted(ls):
            normalized = word.replace("ё", "е")
            known = normalized.capitalize() in token or word.capitalize() in token
            rows.append(f"{i}\t{int(known)}\t{word}\n")
            types[known] += 1
        print(i, types)
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_bytes("".join(rows).encode())
    print(
        dest,
        len(rows),
        hashlib.sha256(dest.read_bytes()).hexdigest(),
        time.monotonic() - t,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--output", type=Path, default=Path("runs/relay/dictation/lexicon.tsv")
    )
    p.add_argument("--vocab", type=Path, default=Path(".local/models/ru_tokens.json"))
    p.add_argument("--fields-only", action="store_true")
    a = p.parse_args()
    build(a.output, a.vocab, a.fields_only)
