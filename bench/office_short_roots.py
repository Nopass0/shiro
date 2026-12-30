"""Восстановить короткие основы с длинной общей частью окончаний."""

import argparse
import hashlib
import json
from os.path import commonprefix
from pathlib import Path

from bench.office_declension import check, group_rows, pack
from bench.office_paradigms import BANNED, REV, WORD, masks, paradigms

SHA = "4c0a8467c07f3e028980727b49bf253b4060e29c668d3950485dab0a55dafa3b"


def collect(d):
    base = paradigms(d)
    keys = {}
    for index in range(len(d.paradigms)):
        info = d.build_paradigm_info(index)
        _, tag, origin = info[0]
        if (index, 0) not in base or tag.POS not in ("ADJF", "NOUN"):
            continue
        forms = [
            e.replace("ё", "е")
            for p, t, e in info
            if not p and t.POS == tag.POS and not BANNED.intersection(t.grammemes)
        ]
        shared = commonprefix(forms)
        if not shared or not all("а" <= c <= "я" for c in shared):
            continue
        suffixes = tuple(
            sorted(
                {
                    (e[len(shared) :], masks(tag))
                    for e in forms
                    if all("а" <= c <= "я" for c in e) and len(e) - len(shared) <= 8
                }
            )
        )
        if len(suffixes) >= 2:
            keys[index, 0] = len(origin), shared, suffixes
    gathered = set()
    for word, key in d.words.iteritems():
        if key not in keys or not WORD.fullmatch(word):
            continue
        n, shared, suffix = keys[key]
        stem = word[: len(word) - n].replace("ё", "е")
        # Неподвижная часть переносится в основу сразу для всех словоформ.
        if len(stem) < 3 <= len(stem + shared):
            gathered.add((stem + shared, suffix))
    kinds = sorted({row[1] for row in gathered})
    ids = {g: i for i, g in enumerate(kinds)}
    pairs = sorted((stem, ids[g]) for stem, g in gathered)
    return json.dumps(
        [kinds, pairs], ensure_ascii=False, separators=(",", ":")
    ).encode()


def save(blob, dest):
    if hashlib.sha256(blob).hexdigest() != SHA:
        raise ValueError("Различаются дополнительные словоформы")
    groups, rows = json.loads(blob)
    roots = group_rows(rows)
    output = pack(groups, roots, 16)
    if not check(output, groups, roots):
        raise RuntimeError("Потери в кодировании")
    with dest.open("xb") as f:
        f.write(output)
    return {
        "sha256": hashlib.sha256(output).hexdigest(),
        "bytes": len(output),
        "classes": len(groups),
        "roots": len(roots),
        "records": len(rows),
        "endings": sum(map(len, groups)),
        "source_sha256": SHA,
    }


if __name__ == "__main__":
    from pymorphy3 import MorphAnalyzer

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    d = MorphAnalyzer().dictionary
    if int(d.meta["source_revision"]) != REV:
        raise ValueError("Проверь версию OpenCorpora")
    print(json.dumps(save(collect(d), cli.parse_args().dest), indent=2))
