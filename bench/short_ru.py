"""Check whether Golos Crowd includes usable isolated name/city utterances.

Inspect only the transcript columns and footer through byte ranges. The
downloaded content is not used for training. Keep only population counts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import os
import re
import struct
import tempfile
from collections import Counter
from pathlib import Path

from shira.one_value import read_lexicon

ROOT = "https://huggingface.co/datasets/bonlime/golos-test/resolve/ce3c06f0b17979a1d8295a1cbc73396b8e9b0040/crowd/"
FILES = (
    (430487193, "c96d5accdc60a7b245ec4c786fa0cb4699d39e5639a89f733764d28ccf973fe7"),
    (434527119, "bf2e268b889307bc7ec0361c0f7df3b77c22bf8e943f2726d795fbf4e3c7cff4"),
    (427233753, "ba694297e728d69969eb606d5653e953a1c5246776431dff0d02ddd9c9a55c07"),
)


def fetch(index, start, stop):
    import requests

    size = FILES[index][0]
    if not 0 <= start < stop <= size or stop - start > 2**20:
        raise ValueError("unexpected range")
    with requests.get(
        ROOT + f"test-{index:05d}-of-00003.parquet",
        stream=True,
        headers={"Range": f"bytes={start}-{stop - 1}"},
        timeout=20,
    ) as r:
        if (
            r.status_code != 206
            or r.headers.get("Content-Range") != f"bytes {start}-{stop - 1}/{size}"
        ):
            raise ValueError((r.status_code, r.headers.get("Content-Range")))
        data = r.raw.read(stop - start + 1)
        if len(data) != stop - start:
            raise ValueError("unexpected length")
    return start, data


def transcript(index):
    import pyarrow.parquet as pq

    size = FILES[index][0]
    _, tail = fetch(index, size - 65536, size)
    s = struct.unpack("<I", tail[-8:-4])[0] + 8
    if s > 65536 or tail[-4:] != b"PAR1":
        raise ValueError("unexpected parquet")
    md = pq.read_metadata(io.BytesIO(b"PAR1" + tail[-s:]))
    if md.num_rows > 4000 or md.num_row_groups > 18:
        raise ValueError("oversized partition")
    with tempfile.TemporaryFile() as h:
        h.write(b"PAR1")
        h.seek(size - s)
        h.write(tail[-s:])
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            pending = []
            for r in range(md.num_row_groups):
                col = md.row_group(r).column(3)
                if col.path_in_schema != "text":
                    raise ValueError("missing text")
                start = col.dictionary_page_offset or col.data_page_offset
                pending.append(
                    pool.submit(fetch, index, start, start + col.total_compressed_size)
                )
            for job in pending:
                start, chunk = job.result()
                h.seek(start)
                h.write(chunk)
        h.flush()
        h.seek(0, os.SEEK_SET)
        return pq.ParquetFile(h).read(columns=["text"], use_threads=False).to_pylist()


def inventory(lexicon):
    table = read_lexicon(lexicon)
    total = Counter()
    for i in range(len(FILES)):
        rows = transcript(i)
        n = Counter()
        for r in rows:
            text = r["text"].lower().replace("ё", "е")
            words = re.findall("[а-я]+", text)
            n["all"] += 1
            n["one_word"] += len(words) == 1
            for name, bank in table.items():
                n[name + "_any"] += int(any(k in bank.original for k in words))
                n[name + "_solo"] += int(len(words) == 1 and words[-1] in bank.original)
                n[name + "_prompt"] += int(
                    len(words) == 2 and words[0] == name and words[-1] in bank.original
                )
        print(i, n, flush=True)
        total += n
    print("all", total)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lexicon", type=Path, default=Path("models/slot_words.tsv"))
    inventory(p.parse_args().lexicon)
