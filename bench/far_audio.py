"""Evaluate the fixed Russian model on real far-field speech.
Do not retain waveform, transcripts, names, speaker embeddings or IDs.
Only aggregate metrics and per-index error counts leave the machine.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from bench.letter_trace import Capture
from bench.tone_paired import peak
from shira.hearing import Listener
from shira.language import clean
from shira.ocr import session

URL = "https://huggingface.co/datasets/bonlime/golos-test/resolve/ce3c06f0b17979a1d8295a1cbc73396b8e9b0040/farfield/test-00000-of-00001.parquet"
SHA = "54fc11aba1118d0d39483d686928f85bcde1ee11db0664fd010b69670b94e9ec"
SIZE = 324745016


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pcm(samples):
    # libsndfile does not apply automatic scaling when a float-format WAV
    # is read into an integer destination. Convert exactly once here.
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("expected a finite, single channel")
    return (
        (np.clip(samples, -1.0, 1.0) * 32768).round().clip(-32768, 32767).astype("<i2")
    )


def dataset(path, online=False):
    import pyarrow.parquet as pq
    import soundfile as sf

    if online and not path.exists():
        import requests

        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".part")
        with (
            requests.get(URL, stream=True, timeout=(12, 90)) as r,
            tmp.open("xb") as out,
        ):
            r.raise_for_status()
            for chunk in r.iter_content(262144):
                if out.tell() + len(chunk) > SIZE:
                    raise ValueError("unexpected server content")
                out.write(chunk)
        if digest(tmp) != SHA:
            raise ValueError("wrong hash")
        tmp.rename(path)
    if digest(path) != SHA:
        raise ValueError("mismatched Golos test file")
    source = pq.ParquetFile(path)
    if source.metadata.num_rows != 1916:
        raise ValueError("wrong row count")
    for batch in source.iter_batches(
        batch_size=16, columns=["audio", "text"], use_threads=False
    ):
        for row in batch.to_pylist():
            buf = row["audio"]["bytes"]
            if len(buf) > 2**20:
                raise ValueError("file too large")
            samples, rate = sf.read(io.BytesIO(buf), dtype="float32")
            samples = pcm(samples)
            if rate != 16000 or samples.ndim != 1:
                raise ValueError("expected mono, 16 kHz")
            yield clean(row["text"]), samples


def load(source, base, threads):
    model = Listener.__new__(Listener)
    model.asr = Capture(session(source, threads))
    raw = json.loads((base / "asr_vocab.json").read_text(encoding="utf8"))
    model.symbols = {v: k.replace("|", " ") for k, v in raw.items()}
    model.reset()
    return model


def run(args):
    import onnxruntime as ort

    source = args.model or args.base / "tone.onnx"
    s = load(source, args.base, args.threads)
    s.transcribe(np.zeros(4800, dtype="<i2"))
    post = peak()
    rows = []
    cpu_ms = []
    wall_ms = []
    clock = time.perf_counter()
    start = 0
    ident = {
        "input": "float32 x 32768 and clip",
        "files": SHA,
        "model": digest(source),
        "count": args.count,
        "ort": ort.__version__,
        "threads": args.threads,
    }
    if args.resume and args.output.is_file():
        prev = json.loads(args.output.read_text(encoding="utf8"))
        if prev["parameters"] != ident:
            raise ValueError("different benchmark")
        rows = prev["items"]
        start = len(rows)

    def write():
        a = np.array(rows)
        report = {
            "parameters": ident,
            "startup_peak": post,
            "peak_bytes": peak(),
            "schema": [
                "words",
                "errors",
                "chars",
                "edits",
                "samples",
                "cpu_ms",
                "elapsed_ms",
                "first_word_error",
            ],
            "progress": len(rows),
            "items": rows,
            "words": int(a[:, 0].sum()),
            "errors": int(a[:, 1].sum()),
            "exact": int((a[:, 1] == 0).sum()),
            "wer": round(a[:, 1].sum() / max(a[:, 0].sum(), 1), 6),
            "cer": round(a[:, 3].sum() / max(a[:, 2].sum(), 1), 6),
            "first_word_errors": int(a[:, 7].sum()),
            "cpu_rtf": round(16 * a[:, 5].sum() / a[:, 4].sum(), 5),
            "rtf": round(16 * a[:, 6].sum() / a[:, 4].sum(), 5),
            "frame_cpu_ms": np.round(np.percentile(cpu_ms, [50, 95]), 3).tolist(),
            "frame_wall_ms": np.round(np.percentile(wall_ms, [50, 95]), 3).tolist(),
        }
        args.output.parent.mkdir(exist_ok=True, parents=True)
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report) + "\n", encoding="utf8")
        tmp.replace(args.output)
        print(
            len(rows),
            report["errors"],
            report["words"],
            report["cpu_rtf"],
            round(time.perf_counter() - clock),
            flush=True,
        )

    for i, (ref, y) in enumerate(dataset(args.data, args.online)):
        if i >= args.count:
            break
        if i < start:
            continue
        s.reset()
        s.asr.rows.clear()
        x = np.pad(y, (0, (-len(y)) % 4800 + 14400))
        b = time.perf_counter()
        c = time.process_time()
        for block in x.reshape(-1, 4800):
            prev_cpu = time.process_time()
            prev_wall = time.perf_counter()
            s.recognize(block)
            cpu_ms.append((time.process_time() - prev_cpu) * 1000)
            wall_ms.append((time.perf_counter() - prev_wall) * 1000)
        elapsed = round((time.perf_counter() - b) * 1000, 3)
        cpu = round((time.process_time() - c) * 1000, 3)
        hyp = clean(s.buffer)
        first = int(ref.split()[:1] != hyp.split()[:1])
        rows.append(
            [
                len(ref.split()),
                Levenshtein.distance(ref.split(), hyp.split()),
                len(ref),
                Levenshtein.distance(ref, hyp),
                len(y),
                cpu,
                elapsed,
                first,
            ]
        )
        if len(rows) % 100 == 0 or len(rows) == 8:
            write()
    if cpu_ms:
        write()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--data", type=Path, default=Path("data/raw/golos.parquet"))
    p.add_argument("--model", type=Path)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--count", type=int, default=1916)
    p.add_argument("--online", action="store_true")
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
