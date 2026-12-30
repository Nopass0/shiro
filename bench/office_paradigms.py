"""Собрать производный справочник грамматических форм. OpenCorpora CC BY-SA 3.0."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from bench.office_inflect_data import REV

NOUN, ADJ, PART, VERB = 1, 2, 4, 8
BANNED = {
    "Name",
    "Geox",
    "Surn",
    "Patr",
    "Abbr",
    "Orgn",
    "Trad",
    "Slng",
    "Erro",
    "Arch",
}
WORD = re.compile("[а-яё]{3,20}")


def masks(tag):
    if tag.POS == "NOUN":
        return NOUN
    if tag.POS == "ADJF":
        return ADJ
    if tag.POS in ("PRTF", "PRTS") and "pssv" in tag:
        return PART
    if tag.POS == "VERB" and "past" in tag:
        return VERB
    return 0


def paradigms(dictionary):
    table = {}
    for idx in range(len(dictionary.paradigms)):
        info = dictionary.build_paradigm_info(idx)
        _, tag, origin = info[0]
        if tag.POS not in ("NOUN", "ADJF", "INFN") or BANNED.intersection(
            tag.grammemes
        ):
            continue
        suffix = {}
        for prefix, t, ending in info:
            mark = masks(t)
            if (
                prefix
                or len(ending) > 8
                or not mark
                or BANNED.intersection(t.grammemes)
            ):
                continue
            end = ending.replace("ё", "е")
            if all("а" <= c <= "я" for c in end):
                suffix[end] = suffix.get(end, 0) | mark
        if len(suffix) >= 2:
            table[idx, 0] = (len(origin), tuple(sorted(suffix.items())))
    return table


def source():
    from pymorphy3 import MorphAnalyzer

    d = MorphAnalyzer().dictionary
    if int(d.meta["source_revision"]) != REV:
        raise ValueError("Проверь версию русского словаря.")
    mapping = paradigms(d)
    rows = set()
    for word, key in d.words.iteritems():
        if key not in mapping or not WORD.fullmatch(word):
            continue
        n, entries = mapping[key]
        stem = word[: len(word) - n].replace("ё", "е")
        if len(stem) >= 3:
            rows.add((stem, entries))
    kinds = sorted({v for _, v in rows})
    ids = {v: i for i, v in enumerate(kinds)}
    return kinds, sorted((stem, ids[group]) for stem, group in rows)


def build(dest):
    groups, rows = source()
    freq = Counter(v for s, v in rows)
    print(f"{len(groups)} классов и {len(rows)} записей", flush=True)
    print(f"{len(freq)} активны, {sum(len(g) for g in groups)} окончаний", flush=True)
    raw = json.dumps([groups, rows], ensure_ascii=False, separators=(",", ":")).encode()
    print(hashlib.sha256(raw).hexdigest(), len(raw), flush=True)
    with dest.open("xb") as f:
        f.write(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    build(p.parse_args().dest)
