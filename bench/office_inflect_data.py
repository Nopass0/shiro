"""Пары словоформ OpenCorpora для обучения локальной подсказки в таблицах.

Редакция 417150, https://opencorpora.org/dict.php, CC BY-SA 3.0.
Условия https://creativecommons.org/licenses/by-sa/3.0/.
Исходники и выходной набор в репозиторий не помещаются. Читается только
русский морфологический словарь публичного пакета. Корпус команд и файлы
пользователей не участвуют.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

SEED = 450781
REV = 417150
CATEGORIES = ("NOUN", "ADJF", "INFN")
WORD = re.compile("[а-яё]{4,20}")


def terms():
    import pymorphy3

    dictionary = pymorphy3.MorphAnalyzer().dictionary
    if int(dictionary.meta["source_revision"]) != REV:
        raise ValueError("Нужен исходный русский словарь, редакция 417150.")
    lookup = {}
    for i in range(len(dictionary.paradigms)):
        info = dictionary.build_paradigm_info(i)
        _, tag, origin = info[0]
        if tag.POS not in CATEGORIES or any(
            value in tag
            for value in [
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
                "anim",
            ]
        ):
            continue
        # У глаголов интересны только формы, встречающиеся в подписях операций
        # и запросах. Для имён и прилагательных меняются число и падеж.
        forms = []
        for prefix, t, suffix in info:
            if prefix or len(suffix) > 8:
                continue
            if t.POS == "VERB" and "past" not in t:
                continue
            if t.POS in ("NOUN", "ADJF", "PRTS", "PRTF", "VERB"):
                forms.append(suffix.replace("ё", "е"))
        forms = tuple(dict.fromkeys(forms))
        if len(forms) >= 3:
            lookup[(i, 0)] = (tag.POS, len(origin), forms)
    seen = set()
    for word, key in dictionary.words.iteritems():
        if key not in lookup or not WORD.fullmatch(word):
            continue
        pos, n, forms = lookup[key]
        root = word[: len(word) - n].replace("ё", "е")
        if len(root) < 3 or root in seen:
            continue
        seen.add(root)
        yield pos, root, forms


def build(dest, seed=SEED):
    from importlib.metadata import version

    rng = random.Random(seed)
    pools = defaultdict(list)
    for pos, stem, suffixes in terms():
        pools[pos].append((stem, suffixes))
    out = []
    counts = {}
    for category in CATEGORIES:
        pool = pools[category]
        selected = rng.sample(pool, min(len(pool), 12800))
        counts[category] = [len(pool), len(selected)]
        out.extend([category, a, b] for a, b in selected)
    rng.shuffle(out)
    raw = json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode()
    print(
        json.dumps(
            {
                "seed": seed,
                "revision": REV,
                "classes": counts,
                "entries": len(out),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "pymorphy3": version("pymorphy3"),
                "dict": version("pymorphy3-dicts-ru"),
            }
        ),
        flush=True,
    )
    with dest.open("xb") as stream:
        stream.write(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    build(p.parse_args().output)
