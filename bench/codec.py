"""Single-CPU streaming codec timings. Each configuration runs in a fresh process."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from shira.codec import (
    FRAME_SAMPLES,
    MAX_BLOCK,
    MODEL,
    RESERVE,
    SAMPLE_RATE,
    SOURCE,
    STAGES,
    Codec,
    _Resampler,
)

FULL = "moss_audio_tokenizer_decode_full.onnx"
MIB = 1024**2
CASES = ((1, 1), (1, 4), (1, 8), (4, 8))


def _memory():
    """Whole process resident and peak working set, including Python and ORT."""
    if sys.platform == "linux":
        fields = {}
        for line in Path("/proc/self/status").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in {"VmRSS", "VmHWM"}:
                fields[key] = int(value.split()[0]) * 1024
        return fields["VmRSS"], fields["VmHWM"]
    if sys.platform == "win32":
        import ctypes as ct

        class Counters(ct.Structure):
            _fields_ = [
                ("length", ct.c_uint32),
                ("faults", ct.c_uint32),
                ("data", ct.c_size_t * 8),
            ]

        counters = Counters()
        counters.length = ct.sizeof(counters)
        process = ct.c_void_p(-1)  # pseudo-handle of this process
        if ct.windll.psapi.GetProcessMemoryInfo(
            process, ct.byref(counters), counters.length
        ):
            peak, rss = counters.data[:2]
            if peak >= rss > 0:
                return rss, peak
    return None, None


def _mib(size):
    return round(size / MIB, 2) if size is not None else None


def _sample(path, count):
    with np.load(path, allow_pickle=False) as data:
        keys = sorted(
            (k for k in data if k.startswith("a") and k[1:].isdigit()),
            key=lambda k: int(k[1:]),
        )
        items = [np.ascontiguousarray(data[k], dtype=np.int32) for k in keys]
    items.sort(key=len)
    if count < 1 or not items:
        raise ValueError("Missing benchmark sequences")
    indices = np.round(np.linspace(0, len(items) - 1, min(len(items), count))).astype(
        int
    )
    return [items[i] for i in indices]


def _quantiles(values):
    p50, p95, peak = np.percentile(values, [50, 95, 100])
    return {
        "p50": round(float(p50), 4),
        "p95": round(float(p95), 4),
        "max": round(float(peak), 4),
    }


class _Full:
    """Offline baseline with the original stereo graph and matched mono FIR."""

    def __init__(self, folder):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(folder / FULL), opts, providers=["CPUExecutionProvider"]
        )

    def frames(self, codes, first, batch):
        pcm, length = self.session.run(
            None,
            {
                "audio_codes": codes[None],
                "audio_code_lengths": np.array([len(codes)], np.int32),
            },
        )
        mono = _Resampler()
        yield np.concatenate((mono.add(pcm[0, :, : length[0]]), mono.finish()))


def _run(decoder, codes, first, batch):
    cpu = time.process_time()
    start = tick = time.perf_counter()
    durations, total = [], 0
    for piece in decoder.frames(codes, first=first, batch=batch):
        now = time.perf_counter()
        if len(piece) > 10:  # exclude standalone FIR flush from block percentiles
            durations.append(1000 * (now - tick))
        tick = now
        total += len(piece)
    elapsed = time.perf_counter() - start
    cpu = time.process_time() - cpu
    if total != len(codes) * FRAME_SAMPLES:
        raise ValueError("Lost samples")
    return elapsed, cpu, durations


def measure(folder, model, tokens, count, mode, first, batch):
    cases = _sample(tokens, count)
    before, _ = _memory()
    start = time.perf_counter()
    if mode == "full":
        decoder = _Full(folder)
    else:
        decoder = Codec(model=folder / SOURCE if mode == "step" else model)
        if decoder.optimized != (mode == "fast"):
            raise ValueError("Unexpected model type")
    init = 1000 * (time.perf_counter() - start)
    ready, _ = _memory()
    _, _, cold = _run(decoder, cases[0], first, batch)
    firsts, blocks, ratios = [], [], []
    elapsed_sum = cpu_sum = 0.0
    for codes in cases:
        elapsed, cpu, dt = _run(decoder, codes, first, batch)
        elapsed_sum += elapsed
        cpu_sum += cpu
        firsts.append(dt[0])
        blocks.extend(dt)
        ratios.append(elapsed / (len(codes) * FRAME_SAMPLES / SAMPLE_RATE))
    rss, peak = _memory()
    duration = sum(map(len, cases)) * FRAME_SAMPLES / SAMPLE_RATE
    return {
        "mode": mode,
        "first": first,
        "batch": batch,
        "count": len(cases),
        "audio_seconds": duration,
        "session_ms": round(init, 3),
        "cold_first_ms": round(cold[0], 3),
        "first_ms": _quantiles(firsts),
        "block_ms": _quantiles(blocks),
        "rtf_per_utterance": _quantiles(ratios),
        "rtf": round(elapsed_sum / duration, 5),
        "cpu_rtf": round(cpu_sum / duration, 5),
        "rss_base_mib": _mib(before),
        "rss_session_mib": _mib(ready),
        "rss_final_mib": _mib(rss),
        "rss_peak_mib": _mib(peak),
    }


def _weights(path):
    import onnx

    graph = onnx.load(path, load_external_data=False).graph
    # One logical read of every non-embedding parameter per inference call.
    # The codebook table itself is only indexed for the 16 selected vectors.
    tables = {n.input[0] for n in graph.node if n.op_type == "Gather"}
    payload = sum(
        math.prod(i.dims) * onnx.helper.tensor_dtype_to_np_dtype(i.data_type).itemsize
        for i in graph.initializer
        if i.name not in tables
    )
    return {"nodes": len(graph.node), "coefficient_bytes": payload}


def traffic(folder, model):
    source = _weights(folder / SOURCE)
    optimized = _weights(model)
    # K and V, four heads, 64 float32 elements per head. This is logical data
    # volume, not a measurement of DRAM traffic, CPU cache misses or temporaries.
    per_step = 2 * 4 * 64 * 4
    window = per_step * sum(depth * w for _, depth, w in STAGES)
    append = per_step * sum(depth * rate for rate, depth, _ in STAGES)
    return {
        "scope": "logical FP32 coefficients and K/V extents, excludes activations and temporary copies, not DRAM counters",
        "step": source,
        "fast": optimized,
        "kv_window_bytes": window,
        "fast_kv_reserved_bytes": window + RESERVE * append,
        "fast_kv_append_bytes_per_frame": append,
        "fast_kv_reserve_frames": RESERVE,
        "maximum_graph_batch": MAX_BLOCK,
        "step_output_bytes_per_frame": 3840 * 2 * 4,
        "fast_output_bytes_per_frame_with_halo": 32 * 60 * 4,
        "pcm_bytes_per_frame": FRAME_SAMPLES * 4,
    }


def environment():
    cpu = platform.processor()
    if sys.platform == "linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    return {
        "os": platform.system(),
        "cpu": cpu,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "onnxruntime": ort.__version__,
        "threads": 1,
    }


def compare(folder, model, tokens, count):
    runs = []
    env = dict(os.environ)
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = "1"
    configs = [(mode, a, b) for a, b in CASES for mode in ("step", "fast")]
    for mode, first, batch in [*configs, ("full", 0, 0)]:
        args = [
            sys.executable,
            "-B",
            "-m",
            "bench.codec",
            "--folder",
            str(folder),
            "--model",
            str(model),
            "--tokens",
            str(tokens),
            "--count",
            str(count),
            "--worker",
            mode,
            "--first",
            str(first),
            "--batch",
            str(batch),
        ]
        output = subprocess.check_output(args, text=True, env=env)
        row = json.loads(output)
        runs.append(row)
        print(
            f"{mode} ({first},{batch})  first {row['first_ms']['p50']} ms  RTF {row['rtf']}  peak {row['rss_peak_mib']} MiB",
            flush=True,
        )
    return {
        "environment": environment(),
        "sample_frames": [len(item) for item in _sample(tokens, count)],
        "runs": runs,
        "logical_volume": traffic(folder, model),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("data/raw/moss"))
    parser.add_argument("--model", type=Path, default=Path("runs/codec") / MODEL)
    parser.add_argument(
        "--tokens", type=Path, default=Path("data/raw/voice2/tokens.npz")
    )
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", choices=["step", "fast", "full"])
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    common = (args.folder, args.model, args.tokens, args.count)
    if args.worker:
        report = measure(*common, args.worker, args.first, args.batch)
    else:
        report = compare(*common)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
