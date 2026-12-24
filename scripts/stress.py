"""Pack a 3M-entry stress dictionary as <8 bytes/entry, ready for paging."""

import gzip
import re
from pathlib import Path

import numpy as np

from shira.pronounce import VOWELS, key


def pack(src=Path("data/raw/tts"), out=Path(".local/models")):
    out.mkdir(parents=True, exist_ok=True)
    pat = re.compile(r'"([а-яё]+)"\s*:\s*"([а-яё]*\+[а-яё]+)"')

    def items():
        with gzip.open(src / "accents.json.gz", "rt", encoding="utf8") as inp:
            for line in inp:
                m = pat.search(line)
                if not m:
                    continue
                w, a = m.groups()
                if w != a.replace("+", "") or len(w) >= 64 or "ё" in w:
                    continue
                if sum(c in VOWELS for c in w) < 2:
                    continue
                yield key(w) | a.index("+")

    table = np.fromiter(items(), dtype="<u8")
    table.sort()
    if len(table) < 1_000_000:
        raise RuntimeError("empty stress table")
    if (np.diff(table >> 6) == 0).any():
        raise ValueError("ambiguous stress key")
    table.tofile(out / "accent.bin")
    print(len(table), table.nbytes)


if __name__ == "__main__":
    pack()
