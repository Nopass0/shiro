"""Проверяемое сжатие связей основы с грамматической парадигмой."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from collections import defaultdict
from pathlib import Path

INPUT = "6678c5f86cacc6b1682c673d3205f0aab24880aeb7aef8e2960262b94fb401f5"
MAGIC = b"SOD1"
HEADER = struct.Struct("<4sHHIII")
BLOCK = 16
MAX_STEM = 20
MAX_SUFFIX = 8
NOUN, ADJ, PART, VERB = 1, 2, 4, 8


def read(path):
    b = path.read_bytes()
    if hashlib.sha256(b).hexdigest() != INPUT:
        raise ValueError("Изменился набор грамматических форм.")
    return json.loads(b)


def encode(s):
    if not all("а" <= c <= "я" for c in s):
        raise ValueError("Только строчные русские буквы")
    return bytes(ord(c) - ord("а") + 1 for c in s)


def strip_prefix(old, new):
    shared = 0
    while shared < min(len(old), len(new)) and old[shared] == new[shared]:
        shared += 1
    return shared, new[shared:]


def group_rows(rows):
    roots = defaultdict(list)
    for s, k in rows:
        roots[s].append(k)
    return roots


def pack(groups, roots, block):
    suffixes = bytearray()
    offsets = []
    for group in groups:
        offsets.append(len(suffixes))
        for end, tag in group:
            assert len(end) <= MAX_SUFFIX and tag in (NOUN, ADJ, PART, VERB)
            suffixes.append((tag << 4) + len(end))
            suffixes.extend(encode(end))
    offsets.append(len(suffixes))
    blocks = []
    records = bytearray()
    previous = ""
    for i, s in enumerate(sorted(roots)):
        if i % block == 0:
            blocks.append(len(records))
            previous = ""
        shared, tail = strip_prefix(previous, s)
        ids = sorted(roots[s])
        if not 3 <= len(s) <= MAX_STEM or not 0 < len(ids) <= 31 or not tail:
            raise ValueError("Размер записи превышает границы.")
        records.extend(struct.pack("<H", shared | (len(tail) << 5) | (len(ids) << 10)))
        records.extend(encode(tail))
        records.extend(struct.pack(f"<{len(ids)}H", *ids))
        previous = s
    blocks.append(len(records))
    start = HEADER.pack(
        MAGIC,
        len(groups),
        block,
        len(roots),
        sum(map(len, roots.values())),
        sum(map(len, groups)),
    )
    return (
        start
        + struct.pack(f"<{len(offsets) + len(blocks)}I", *offsets, *blocks)
        + suffixes
        + records
    )


def check(data, groups, roots):
    expected = (
        MAGIC,
        len(groups),
        len(roots),
        sum(map(len, roots.values())),
        sum(map(len, groups)),
    )
    magic, count, block, n_stems, n, forms = HEADER.unpack_from(data)
    assert (magic, count, n_stems, n, forms) == expected
    blocks = (n_stems + block - 1) // block
    a, b = count + 1, blocks + 1
    index = struct.unpack_from(f"<{a + b}I", data, HEADER.size)
    offset = HEADER.size + 4 * (a + b)

    def decode(pos, size):
        s = data[pos : pos + size]
        assert all(1 <= v <= 32 for v in s)
        return "".join(chr(v + ord("а") - 1) for v in s)

    for i, group in enumerate(groups):
        pos = offset + index[i]
        got = []
        while pos < offset + index[i + 1]:
            h = data[pos]
            k = h & 15
            got.append([decode(pos + 1, k), h >> 4])
            pos += 1 + k
        assert got == group and pos == offset + index[i + 1]
    first = offset + index[a - 1]
    keys = sorted(roots)
    for i in range(blocks):
        old = ""
        pos = first + index[a + i]
        for s in keys[i * block : (i + 1) * block]:
            h = struct.unpack_from("<H", data, pos)[0]
            base, size, k = h & 31, (h >> 5) & 31, h >> 10
            got = old[:base] + decode(pos + 2, size)
            pos += size + 2
            values = struct.unpack_from(f"<{k}H", data, pos)
            assert got == s and sorted(roots[s]) == list(values)
            pos += 2 * k
            old = s
        assert pos == first + index[a + i + 1]
    if pos != len(data):
        raise ValueError("Лишние байты")
    return True


def export(source, dest):
    groups, rows = read(source)
    roots = group_rows(rows)
    fixed = (
        len(rows) * 2
        + sum(len(x) + 2 for x in roots)
        + sum(1 + len(e) for g in groups for e, t in g)
    )
    comparisons = {}
    final = None
    for n in (8, 16, 32, 64):
        packed = pack(groups, roots, n)
        assert check(packed, groups, roots)
        comparisons[str(n)] = len(packed)
        if n == BLOCK:
            final = packed
    assert final
    metadata = {
        "revision": 417150,
        "source_sha256": INPUT,
        "groups": len(groups),
        "stems": len(roots),
        "associations": len(rows),
        "entries": sum(map(len, groups)),
        "forms": sum(len(groups[k]) for s, k in rows),
        "max_classes": max(map(len, roots.values())),
        "without_prefix_coding": fixed,
        "record_bytes_by_block_size": comparisons,
        "block": BLOCK,
        "bytes": len(final),
        "sha256": hashlib.sha256(final).hexdigest(),
    }
    with dest.open("xb") as f:
        f.write(final)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    export(args.source, args.dest)
