"""Evaluate reversible experiments on temporary copies of the exported decoder."""

from __future__ import annotations

import argparse
import gc
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

from bench.codec import _sample, environment
from shira.codec import FRAME_SAMPLES, MODEL, SAMPLE_RATE, Codec

MODES = (
    "fp32",
    "runtime_optimizations",
    "no_prepack",
    "skip_norm",
    "fast_gelu",
    "ffn_int8",
    "linear_int8",
)


def _fuse_residuals(graph):
    # Keep both the normalized value and the residual for the subsequent add.
    previous = None
    result = []
    for node in graph.node:
        if (
            node.op_type == "LayerNormalization"
            and previous is not None
            and previous.op_type == "Add"
        ):
            assert previous.output[0] == node.input[0]
            result.pop()
            node = helper.make_node(
                "SkipLayerNormalization",
                [*previous.input, *node.input[1:]],
                [node.output[0], "", "", previous.output[0]],
                domain="com.microsoft",
                epsilon=1e-5,
            )
        result.append(node)
        previous = node
    del graph.node[:]
    graph.node.extend(result)


def _quantize(graph, prefixes):
    params = {p.name: p for p in graph.initializer}
    for node in graph.node:
        if node.op_type != "MatMul" or not node.input[1].startswith(prefixes):
            continue
        name = node.input[1]
        w = numpy_helper.to_array(params[name])
        scale = np.maximum(np.abs(w).max(axis=0) / 127, 1e-12).astype(np.float32)
        quantized = np.rint(w / scale).clip(-127, 127).astype(np.int8)
        zero = np.zeros_like(scale, dtype=np.int8)
        params[name].CopyFrom(numpy_helper.from_array(quantized, name))
        for suffix, data in (("_scale", scale), ("_zero", zero)):
            graph.initializer.append(numpy_helper.from_array(data, name + suffix))
            node.input.append(name + suffix)
        node.domain = "com.microsoft"
        node.op_type = "DynamicQuantizeMatMul"


def _variant(source, mode, tmp):
    if mode in ("fp32", "runtime_optimizations", "no_prepack"):
        return source
    model = onnx.load(source)
    if mode == "fast_gelu":
        for node in model.graph.node:
            if node.op_type == "Gelu":
                node.op_type = "FastGelu"
    elif mode == "skip_norm":
        _fuse_residuals(model.graph)
    elif mode in ("ffn_int8", "linear_int8"):
        prefixes = ("ffn",) if mode == "ffn_int8" else ("ffn", "qkv", "out", "up")
        _quantize(model.graph, prefixes)
    else:
        raise ValueError(mode)
    onnx.save(model, tmp)
    return tmp


class _Experiment(Codec):
    """Use the production stream implementation with different session options."""

    def __init__(self, path, mode):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if mode != "runtime_optimizations":
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if mode == "no_prepack":
            opts.add_session_config_entry("session.disable_prepacking", "1")
        self.session = ort.InferenceSession(
            str(path), opts, providers=["CPUExecutionProvider"]
        )
        self.freq = np.fromstring(
            self.session.get_modelmeta().custom_metadata_map["shiro.invfreq"],
            dtype=np.float32,
            sep=",",
        )
        self.optimized = True


def compare(model, tokens, count, root):
    samples = _sample(tokens, count)
    seconds = sum(map(len, samples)) * FRAME_SAMPLES / SAMPLE_RATE
    report = {
        "environment": environment(),
        "reference": "exported FP32 model with prepacking enabled and graph optimizations disabled",
        "count": len(samples),
        "first": 1,
        "batch": 4,
        "audio_seconds": seconds,
        "runs": [],
    }
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        for mode in MODES:
            path = _variant(model, mode, Path(scratch) / "variant.onnx")
            gc.collect()
            start = time.perf_counter()
            codec = _Experiment(path, mode)
            init_ms = 1000 * (time.perf_counter() - start)
            codec.decode(samples[0][:5])
            cpu = time.process_time()
            start = time.perf_counter()
            audio = np.concatenate([codec.decode(codes) for codes in samples])
            elapsed = time.perf_counter() - start
            cpu = time.process_time() - cpu
            if mode == "fp32":
                ref = audio
            diff = audio - ref
            error = float(np.square(diff, dtype=np.float64).sum())
            energy = float(np.square(ref, dtype=np.float64).sum())
            row = {
                "mode": mode,
                "bytes": path.stat().st_size,
                "session_ms": round(init_ms, 3),
                "rtf": round(elapsed / seconds, 5),
                "cpu_rtf": round(cpu / seconds, 5),
                "snr_db": round(10 * math.log10(energy / error), 4) if error else None,
                "max_abs": float(abs(diff).max()),
            }
            report["runs"].append(row)
            print(row, flush=True)
            del codec
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("runs/codec") / MODEL)
    parser.add_argument(
        "--tokens", type=Path, default=Path("data/raw/voice2/tokens.npz")
    )
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = compare(args.model, args.tokens, args.count, Path("runs/codec"))
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
