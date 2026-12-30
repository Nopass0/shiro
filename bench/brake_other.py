"""One independent, synthetic gTTS control and a held-out English stop test.

gTTS variants in the public corpus share a voice, and may share a waveform.
Never add this corpus to the calibration data. Keep targets separate.
"""

from __future__ import annotations

import argparse
import io
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from bench.brake_packets import render
from bench.duplex import onset
from bench.far_audio import pcm
from bench.preview_rows import PACKET, SilentSpot
from shira.duplex import Front

REV = "aebf1b6b5a317693ba01c2b85e16d7e3f9af6415"
SOURCE = "gosha222/speech_commands_ru"
SHARDS = {
    "train": "35f7e6c81b20c46388e56decf9a072f6d6df6d82449f4e0b811e971cf142f609",
    "validation": "f6fc907496832381ce2e046b3fd02e0fba33a95c391fc54f0eed5d4f57cc7f79",
    "test": "5d5f96bdf121c8e673cd1264cffe0f637d524f1f6f2f928536d8a2ae2fcd7cb7",
}


def gtts(root, online):
    import pyarrow.parquet as pq
    import soundfile as sf

    from scripts.get_vision import download

    for split, digest in SHARDS.items():
        name = f"{split}-00000-of-00001.parquet"
        path = root / name
        if online:
            download(
                f"https://huggingface.co/datasets/{SOURCE}/resolve/{REV}/data/{name}",
                path,
                digest,
            )
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("corpus hash")
        f = pq.ParquetFile(path)
        names = json.loads(f.schema_arrow.metadata[b"huggingface"])["info"]["features"][
            "label"
        ]["names"]
        if len(names) != 5 or "стоп" not in names:
            raise ValueError("bad label")
        for row in f.read(use_threads=False).to_pylist():
            wave, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if rate != 16000:
                raise ValueError(rate)
            yield (
                pcm(wave),
                "gtts_" + names[row["label"]],
                names[row["label"]] == "стоп",
            )


def en(path):
    with np.load(path, allow_pickle=False) as z:
        split = z["split"]
        wave = z["wave"]
        label = z["label"]
        user = z["user"]
        if set(user[split == 2]) & set(user[split != 2]):
            raise ValueError("speaker overlap")
    for i in np.flatnonzero(split == 2):
        yield (
            wave[i],
            "english_stop" if label[i] == "stop" else "english_other",
            label[i] == "stop",
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path("runs/phrases/winbase"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--english", action="store_true")
    p.add_argument("--online", action="store_true")
    a = p.parse_args()
    pipe = Front(a.base, a.models, lambda *_: None, lambda *_: None, lambda *_: None)
    pipe.preview = pipe.gain = None
    pipe.spot = SilentSpot()
    items = en(a.root) if a.english else gtts(a.root, a.online)
    meta = []
    blocks = []
    for i, (x, kind, positive) in enumerate(items):
        y = np.pad(x, (5120, 8192 + (-len(x)) % PACKET))
        z, s, r = render(pipe, y, None)
        meta.append((kind, kind, positive, 5120 + onset(x), len(s)))
        blocks.append((z.astype("e"), s, r))
        if i % 200 == 0:
            print(i, flush=True)
    vals = {
        k: np.asarray(v)
        for k, v in zip(
            ("kind", "group", "target", "first", "n"),
            zip(*meta, strict=True),
            strict=True,
        )
    }
    vals.update(
        {
            k: np.concatenate(v)
            for k, v in zip(
                ("x", "speech", "reset"), zip(*blocks, strict=True), strict=True
            )
        }
    )
    a.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(a.out, **vals)
    print(
        len(meta),
        np.unique(vals["kind"], return_counts=True),
        sha256(a.out.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
