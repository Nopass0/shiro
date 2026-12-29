"""Stream one channel per scene of DEMAND (Thiemann, Ito, Vincent, CC BY 4.0).

The first compressed recording in each of these official ZIPs fits in 11 MB.
Do not count 16 microphones capturing the same room as independent samples.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import struct
import time
import zlib
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

from scripts.get_vocal import GRAPH, sha

ROOT = Path("data/cache/demand")
MANIFEST = Path("data/manifests/demand-first.json")
NAMES = (
    ("DWASHING", "STRAFFIC", "NRIVER"),
    ("OHALLWAY", "TMETRO", "NFIELD"),
    ("OOFFICE", "OMEETING", "DKITCHEN", "TBUS", "TCAR", "NPARK"),
)
LIMIT = 11_000_000
ARCHIVE = "https://zenodo.org/records/1227121/files/{}_16k.zip"


def get(name):
    if name not in sum(NAMES, ()):
        raise ValueError("unknown DEMAND scene")
    for trial in range(5):
        try:
            with requests.get(
                ARCHIVE.format(name),
                stream=True,
                timeout=(10, 100),
                headers={
                    "Range": f"bytes=0-{LIMIT - 1}",
                    "Accept-Encoding": "identity",
                },
            ) as r:
                if r.status_code != 206 or not re.fullmatch(
                    rf"bytes 0-{LIMIT - 1}/\d+", r.headers.get("Content-Range", "")
                ):
                    raise ValueError(f"bad range {r.status_code}")
                block = r.raw.read(LIMIT + 1)
                if len(block) != LIMIT:
                    raise ValueError("short read")
                return block
        except (OSError, requests.RequestException, ValueError) as e:
            if trial == 4:
                raise
            print("retry", name, type(e).__name__, flush=True)
            time.sleep(2**trial)


def first(raw, name):
    # Check every local record before moving forward, never extract a path.
    pos = 0
    for _ in range(8):
        sig, _version, flags, method, _, _, crc, size, output, fn, ex = (
            struct.unpack_from("<4s5H3I2H", raw, pos)
        )
        if sig != b"PK\x03\x04" or flags & 9 or fn > 250 or ex > 4096:
            raise ValueError("zip signature")
        pos += 30
        member = raw[pos : pos + fn].decode("utf8")
        pos += fn + ex
        part = raw[pos : pos + size]
        pos += size
        if not re.fullmatch(name + r"/ch(0[1-9]|1[0-6])\.wav", member):
            continue
        if len(part) != size or not 9000000 <= output <= 10000000 or method != 8:
            raise ValueError("size")
        d = zlib.decompressobj(-15)
        data = d.decompress(part, output + 1)
        if not d.eof or d.unused_data or len(data) != output or zlib.crc32(data) != crc:
            raise ValueError("WAV checksum")
        x, rate = sf.read(io.BytesIO(data), dtype="float32")
        if x.ndim != 1 or rate != 16000 or not np.isfinite(x).all():
            raise ValueError("audio format")
        return x, {
            "name": name,
            "channel": member,
            "sha256": sha(data),
            "bytes": output,
            "samples": len(x),
        }
    raise ValueError("no channel")


def run(collect=False, model=Path(".local/models/yamnet.onnx")):
    from shira.ocr import session

    if sha(model.read_bytes()) != GRAPH:
        raise ValueError("unexpected graph")
    net = session(str(model), 1)
    ROOT.mkdir(exist_ok=True, parents=True)
    if collect:
        if MANIFEST.exists():
            raise FileExistsError(MANIFEST)
    else:
        known = json.loads(MANIFEST.read_text())
        if known["network"] != GRAPH:
            raise ValueError("network")
    records = {}
    for split, items in enumerate(NAMES):
        for name in items:
            out = ROOT / (name + ".npz")
            if out.exists():
                with np.load(out, allow_pickle=False) as d:
                    record = json.loads(str(d["record"]))
            else:
                x, record = first(get(name), name)
                record["split"] = split
                # The Windows recorder supplies a 15600-sample view at
                # each complete 320 ms hop after 31 input blocks of 512.
                windows = np.lib.stride_tricks.sliding_window_view(
                    x[31 * 512 - 15600 :], 15600
                )[::5120]
                mat = []
                for window in windows:
                    y, h = net.run(
                        ["output_0", "output_1"], {"waveform": window.copy()}
                    )
                    mat.append(np.concatenate([y[0], h[0]]))
                mat = np.stack(mat).astype("<f2")
                record["frames"] = len(mat)
                tmp = out.with_suffix(".partial")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, record=json.dumps(record), data=mat)
                tmp.replace(out)
            if not collect and record != known["recordings"][name]:
                raise ValueError(f"DEMAND source mismatch {name}")
            records[name] = record
            print(split, name, record["channel"], record["frames"], flush=True)
    if collect:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(
            json.dumps(
                {
                    "source": "10.5281/zenodo.1227121",
                    "network": GRAPH,
                    "recordings": records,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--collect", action="store_true", help="Only for the initial source inventory."
    )
    run(p.parse_args().collect)
