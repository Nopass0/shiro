"""Read VocalSound sequentially in bounded HTTP ranges and cache YAMNet frames.

Original split files, permission and credits at https://github.com/YuanGongND/vocalsound
VocalSound, Yuan Gong, Jin Yu and James Glass. CC BY-SA 4.0. Only extract
numerical features locally. No audio, speaker names or file paths are exported.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

REV = "dad0fcfa060d5291948f23fad33117068b28e121"
URL = f"https://huggingface.co/datasets/YuxinXie/VocalSound/resolve/{REV}/vs_release_44k.zip"
SIZE = 4_791_672_986
TAIL = 4_786_516_050
SHA = "1930a8aecbf9904ce303e5ff79d9f253b56cb46ba3f499a75d0090500f844d49"
GRAPH = "1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19"
FOLDER = Path("data/cache/vocalsound")
STEP = 20 << 20
CODES = [13, 23, 42, 43, 44, 45]
CATS = ["laughter", "sigh", "cough", "throatclearing", "sneeze", "sniff"]
CLASSES = [
    "/m/01j3sz",
    "/m/07plz5l",
    "/m/01b_21",
    "/m/0dl9sf8",
    "/m/01hsr_",
    "/m/07ppn3j",
]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def get(start, end):
    if not 0 <= start < end <= SIZE or end - start > STEP + 2_000_000:
        raise ValueError("range")
    for trial in range(6):
        try:
            with requests.get(
                URL,
                headers={
                    "Range": f"bytes={start}-{end - 1}",
                    "Accept-Encoding": "identity",
                },
                stream=True,
                timeout=(12, 90),
            ) as r:
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range")
                    != f"bytes {start}-{end - 1}/{SIZE}"
                ):
                    raise ValueError(f"range {start} returned {r.status_code}")
                data = r.raw.read(end - start + 1)
                if len(data) != end - start:
                    raise ValueError("short range")
                return data
        except (OSError, ValueError, requests.RequestException) as exc:
            if trial >= 5:
                raise
            print("retry", trial, start, type(exc).__name__, flush=True)
            time.sleep(1.3**trial)


class Window(io.RawIOBase):
    """Absolute seek for a read-only zip, retaining only one active range."""

    def __init__(self, start, block):
        self.at, self.start, self.block = start, start, block

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, p, whence=0):
        pos = [0, self.at, SIZE][whence] + p
        if pos < 0:
            raise OSError("negative offset")
        self.at = pos
        return pos

    def read(self, n=-1):
        stop = min(SIZE, self.at + n) if n >= 0 else SIZE
        if not self.start <= self.at <= stop <= self.start + len(self.block):
            raise ValueError("range not loaded")
        raw = self.block[self.at - self.start : stop - self.start]
        self.at = stop
        return raw


def header():
    data = get(TAIL, SIZE)
    if (
        sha(data[:411980])
        != "34f05b080f78a475688fbf9f9eb9130a0dda3b2e54087d08b00ab3ade984ebc7"
        or sha(data[411980:])
        != "caaaf03ca529a2b6d335b98eb5707fd449bba20bd823344c361de30eba65413d"
    ):
        raise ValueError("VocalSound directory mismatch")
    win = Window(TAIL, data)
    z = zipfile.ZipFile(win)
    if b"Attribution-ShareAlike 4.0" not in z.read("LICENSE"):
        raise ValueError("license")
    lookup = {}
    speakers = {}
    for split, key in enumerate(["tr", "val", "te"]):
        items = json.loads(z.read(f"datafiles/{key}_rev.json"))["data"]
        if len(items) != [15531, 1855, 3591][split]:
            raise ValueError("counts")
        for row in items:
            spk = row["spk_id"]
            if speakers.setdefault(spk, split) != split:
                raise ValueError("speaker split")
            name = "data_44k/" + row["wav"].rsplit("/", 1)[-1]
            cat = CLASSES.index(row["labels"])
            if name in lookup or not name.endswith("_" + CATS[cat] + ".wav"):
                raise ValueError("label")
            lookup[name] = (split, cat, spk)
    ids = {p: i for i, p in enumerate(sorted(speakers))}
    selected = []
    for e in z.infolist():
        if e.filename in lookup:
            split, cat, spk = lookup[e.filename]
            if e.file_size > 1_200_000 or e.compress_size > 1_200_000:
                raise ValueError("size")
            selected.append((e, split, cat, ids[spk]))
    if len(selected) != len(lookup):
        raise ValueError("missing member")
    selected.sort(key=lambda r: r[0].header_offset)
    # Start at byte 0, read the complete release once, then verify the SHA
    # of all original bytes, including the files excluded by the authors.
    chunks = []
    start = i = 0
    for j, (item, *_) in enumerate(selected):
        if item.header_offset - start >= STEP:
            chunks.append((start, item.header_offset, selected[i:j]))
            start, i = item.header_offset, j
    chunks.append((start, TAIL, selected[i:]))
    return data, z, win, chunks


def observe(raw, graph):
    import soundfile as sf
    from scipy.signal import resample_poly

    wave, rate = sf.read(io.BytesIO(raw), dtype="float32")
    # The "44k" release preserves the original recordings' sample rates.
    if wave.ndim == 2 and 1 <= wave.shape[1] <= 8:
        wave = wave.mean(axis=1)
    if (
        not 8000 <= rate <= 192000
        or wave.ndim != 1
        or not len(wave)
        or not np.isfinite(wave).all()
    ):
        raise ValueError("invalid input sample rate or waveform")
    x = resample_poly(wave, 16000, rate).astype("f")
    x = np.pad(x, (0, max(0, 15600 - len(x))))
    y, h = graph.run(["output_0", "output_1"], {"waveform": x})
    if h.shape != (len(y), 1024) or y.shape[1] != 521 or not 1 <= len(y) <= 160:
        raise ValueError("YAMNet")
    # The pinned network emits one 975 ms view every 480 ms.
    pad = (len(y) - 1) * 7680 + 15600 - len(x)
    chunks = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, (0, max(0, pad))), 15600
    )[::7680][: len(y)]
    energy = np.log10(np.maximum(1e-10, np.mean(chunks * chunks, axis=1)))[:, None]
    v = np.column_stack([energy, y, h]).astype("<f2")
    if not np.isfinite(v).all():
        raise ValueError("invalid feature")
    return v, rate


def write(path, rows, archive, graph, tag):
    arrays = []
    digest = []
    meta = []
    for item, split, category, group in rows:
        raw = archive.read(item)
        if len(raw) != item.file_size:
            raise ValueError("ZIP member")
        v, rate = observe(raw, graph)
        arrays.append(v)
        digest.append(list(hashlib.sha256(raw).digest()))
        meta.append([split, category, group, len(v), rate])
    mat = np.concatenate(arrays)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            data=mat,
            meta=np.array(meta, dtype="<i4"),
            identity=np.asarray(digest, dtype="u1"),
            block=tag,
        )
    tmp.replace(path)
    return len(mat)


def stream(base, model, pilot=0, manifest=None):
    from shira.ocr import session

    if sha(model.read_bytes()) != GRAPH:
        raise ValueError("graph")
    graph = session(str(model), 1)
    base.mkdir(parents=True, exist_ok=True)
    index = base / "verified.json"
    directory, z, win, batches = header()
    if manifest:
        known = json.loads(manifest.read_bytes())
        if known["source"] != SHA or known["network"] != GRAPH:
            raise ValueError("manifest")
    else:
        known = None
    total = Counter()
    t = time.monotonic()
    records = []
    digest = hashlib.sha256()
    n = len(batches) if not pilot else min(len(batches), pilot)
    print(
        "ranges",
        n,
        len(batches),
        "limit",
        max(b - a for a, b, _ in batches),
        flush=True,
    )
    with z, ThreadPoolExecutor(1) as pool:
        next_block = pool.submit(get, *batches[0][:2])
        for i, (lo, hi, rows) in enumerate(batches[:n]):
            raw = next_block.result()
            if i + 1 < n:
                next_block = pool.submit(get, *batches[i + 1][:2])
            digest.update(raw)
            tag = sha(raw)
            if known and tag != known["ranges"][i]["sha256"]:
                raise ValueError("source changed")
            win.block, win.start = raw, lo
            path = base / f"part{i:03}.npz"
            if path.is_file() and known:
                if sha(path.read_bytes()) != known["ranges"][i]["features"]:
                    raise ValueError("cache changed")
                length = known["ranges"][i]["frames"]
            else:
                length = write(path, rows, z, graph, tag)
            total.update(r[1] for r in rows)
            records.append(
                {
                    "id": i,
                    "count": len(rows),
                    "start": lo,
                    "stop": hi,
                    "sha256": tag,
                    "features": sha(path.read_bytes()),
                    "frames": length,
                }
            )
            if (i + 1) % 5 == 0 or i < 2 or i + 1 == n:
                print(
                    i + 1,
                    sum(total.values()),
                    length,
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
    if n < len(batches):
        return
    digest.update(directory)
    if digest.hexdigest() != SHA or [total[i] for i in range(3)] != [15531, 1855, 3591]:
        raise ValueError("full archive checksum")
    record = {
        "source": SHA,
        "revision": REV,
        "network": GRAPH,
        "ranges": records,
        "counts": list(map(total.get, range(3))),
    }
    tmp = index.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(index)
    print("complete", index, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=FOLDER)
    parser.add_argument("--model", type=Path, default=Path(".local/models/yamnet.onnx"))
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--manifest", type=Path)
    p = parser.parse_args()
    stream(p.base, p.model, p.pilot, p.manifest)
