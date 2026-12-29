"""Build a paged ё restoration table from the local RUAccent dictionary.

Pymorphy3 is an offline check. Drop entries for which any known analysis
retains plain е, or recognises a name or abbreviation. Do not export an
analyser, part-of-speech information or a generated transcription.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from shira.pronounce import key

SOURCE = "aa460ebba90de00fbbf3d41d121961f605b98667e45efb7920f127473b15515e"
DISCARD = {"Name", "Surn", "Patr", "Orgn", "Abbr", "Geox", "Trad", "Fixd"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack(source, output):
    from pymorphy3 import MorphAnalyzer

    if digest(source) != SOURCE:
        raise ValueError("expected the same RUAccent input as scripts.get_voice")
    index = defaultdict(set)
    pattern = re.compile(r'"([а-яё]+)"\s*:\s*"([а-яё]*\+[а-яё]+)"')
    counts = Counter()
    with gzip.open(source, "rt", encoding="utf8") as f:
        for line in f:
            if "ё" not in line:
                continue
            match = pattern.search(line)
            if not match or match[1].count("ё") != 1:
                continue
            word = match[1]
            index[word.replace("ё", "е")].add(word)
    analyser = MorphAnalyzer()
    entries = []
    for plain, variants in sorted(index.items()):
        if len(variants) != 1:
            counts["multiple"] += 1
            continue
        word = next(iter(variants))
        options = [x for x in analyser.parse(plain) if x.is_known]
        if not options:
            counts["unavailable"] += 1
            continue
        if any(x.word != word for x in options):
            counts["ambiguous"] += 1
            continue
        if any(x.tag.grammemes & DISCARD for x in options):
            counts["proper"] += 1
            continue
        if len(word) >= 64:
            raise ValueError("ё position exceeds index format")
        entries.append(key(plain) | word.index("ё"))
        counts["kept"] += 1
    a = np.array(entries, dtype="<u8")
    a.sort()
    if not len(a) or (np.diff(a >> 6) == 0).any():
        raise ValueError("empty or ambiguous restoration index")
    output.parent.mkdir(exist_ok=True, parents=True)
    a.tofile(output)
    return {
        "source": SOURCE,
        "filter": {name: version(name) for name in ("pymorphy3", "pymorphy3-dicts-ru")},
        "counts": dict(counts),
        "bytes": output.stat().st_size,
        "sha256": digest(output),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("data/raw/tts/accents.json.gz")
    )
    parser.add_argument("--out", type=Path, default=Path("models/voice_stress.bin"))
    parser.add_argument(
        "--report", type=Path, default=Path("reports/voice_stress_pack.json")
    )
    args = parser.parse_args()
    info = pack(args.source, args.out)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    print(info)


if __name__ == "__main__":
    main()
