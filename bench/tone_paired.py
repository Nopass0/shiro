"""Isolate speed, memory and accuracy in separate one-thread ORT processes."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from bench.fleurs import recordings
from shira.hearing import Listener
from shira.language import clean
from shira.ocr import session


def peak():
    if sys.platform.startswith("linux"):
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes as W

        class P(ctypes.Structure):
            _fields_ = [
                ("cb", W.DWORD),
                ("faults", W.DWORD),
                ("working_peak", ctypes.c_size_t),
                ("other", ctypes.c_size_t * 7),
            ]

        ps = ctypes.windll.psapi.GetProcessMemoryInfo
        ps.argtypes = [W.HANDLE, ctypes.POINTER(P), W.DWORD]
        p = P()
        p.cb = ctypes.sizeof(p)
        if ps(W.HANDLE(-1), ctypes.byref(p), p.cb):
            return p.working_peak
    return None


def trial(args):
    import onnxruntime as ort

    source = args.model or args.base / "tone.onnx"
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    t = time.perf_counter()
    # Don't load the reference model in the compact process.
    model = Listener.__new__(Listener)
    model.asr = session(source, args.threads)
    vocab = json.loads((args.base / "asr_vocab.json").read_text(encoding="utf8"))
    model.symbols = {v: k.replace("|", " ") for k, v in vocab.items()}
    model.reset()
    setup = round(1000 * (time.perf_counter() - t), 2)
    model.transcribe(np.zeros(16000, dtype="i2"))
    after_ready = peak()
    data = []
    times = []
    started = time.perf_counter()
    for i, (key, reference, pcm) in enumerate(recordings()):
        if i >= args.count:
            break
        model.reset()
        arr = np.pad(pcm, (0, (-len(pcm)) % 4800 + 14400))
        start = time.perf_counter()
        cpu = time.process_time()
        for part in arr.reshape(-1, 4800):
            now = time.perf_counter()
            model.recognize(part)
            times.append(time.perf_counter() - now)
        elapsed = time.perf_counter() - start
        process = time.process_time() - cpu
        a, b = clean(reference), clean(model.buffer)
        data.append(
            {
                "file": key,
                "samples": len(pcm),
                "time": round(elapsed, 5),
                "cpu": round(process, 5),
                "errors": Levenshtein.distance(a.split(), b.split()),
                "words": len(a.split()),
                "cedits": Levenshtein.distance(a, b),
                "chars": len(a),
            }
        )
        if i % 10 == 0:
            print(i, data[-1], round(time.perf_counter() - started, 2), flush=True)

    def total(k):
        return sum(x[k] for x in data)

    res = {
        "system": platform.platform(),
        "ort": ort.__version__,
        "sha256": digest,
        "bytes": source.stat().st_size,
        "threads": args.threads,
        "clips": len(data),
        "words": total("words"),
        "errors": total("errors"),
        "wer": round(total("errors") / total("words"), 6),
        "cer": round(total("cedits") / total("chars"), 6),
        "setup_ms": setup,
        "startup_peak": after_ready,
        "peak_bytes": peak(),
        "p50_p95_ms": np.round(np.percentile(times, [50, 95]) * 1000, 3).tolist(),
        "rtf": round(total("time") * 16000 / total("samples"), 5),
        "cpu_rtf": round(total("cpu") * 16000 / total("samples"), 5),
    }
    print(res, flush=True)
    res["trials"] = data
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--model", type=Path)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--count", type=int, default=48)
    trial(p.parse_args())
