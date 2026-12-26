"""Offline SmoothQuant and shared KV experiments for the local FastNano global model.

The local decoder, speaker tables and audio codec are unchanged. Build outputs
and evaluation data stay in runs/qfast. Only NumPy and ORT are used by SharedGlobal.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from shira.nano_cache import SharedGlobal, _phases

ROOT = Path("runs/qfast")
FAST = Path("runs/fast")
BASE = ROOT / "base/global.onnx"
QUANT = FAST / "global.onnx"
SMOOTH = ROOT / "global.onnx"
SHARED = ROOT / "shared.onnx"


def _session(path, threads=1):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        path if isinstance(path, bytes) else str(path),
        opts,
        providers=["CPUExecutionProvider"],
    )


class _Corpus:
    """Teacher forcing uses the exact FP16 tables and FP32 sums of FastNano."""

    def __init__(self):
        with np.load(FAST / "tables.npz", allow_pickle=False) as data:
            self.text = data["text"]
            self.audio = data["audio"]
            self.styles = data["styles"]
            self.ref = data["ref"]
            self.before, self.after, self.suffix = (
                data[key].tolist() for key in ("prefix", "after", "suffix")
            )
        with np.load("data/raw/voice2/shiro.npz", allow_pickle=False) as data:
            self.rows = json.loads(data["manifest"].tobytes())["examples"]
            self.codes = [data[f"a{k}"].astype(np.int32) for k in range(len(self.rows))]
        self.valid = [i for i, r in enumerate(self.rows) if r[2] == "valid"]
        # Calibration is disjoint from every measured validation row.
        train = [i for i, r in enumerate(self.rows) if r[2] == "train"]
        self.calibration = [
            i
            for style in range(3)
            for i in [k for k in train if self.rows[k][1] == style][:2]
        ]

    def sequence(self, ids):
        style = self.styles[self.rows[ids[0]][1]]
        prompt = [4] + self.before + [6] + [8] * len(self.ref) + [7] + self.after
        prefix = self.text[prompt].astype(np.float32)
        i = 2 + len(self.before)
        for j in range(16):
            prefix[i : i + len(self.ref)] += self.audio[j, self.ref[:, j]]
        prefix[i - 1 : i + len(self.ref)] += style
        msg = [token for j in ids for token in self.rows[j][3]]
        text = self.text[msg + self.suffix + [6]].astype(np.float32)
        text[-1] += style
        codes = np.concatenate([self.codes[j] for j in ids])
        speech = np.stack(
            [self.audio[np.arange(16), row].sum(0, dtype=np.float32) for row in codes]
        )
        speech += self.text[9]
        speech += style
        return prefix, text, speech


def _empty():
    return (np.empty((12, 0, 64), np.float32),) * 24


class _DynamicGlobal:
    def __init__(self, model, threads=1):
        self.session = _session(model, threads)
        self.keys = [k.name for k in self.session.get_inputs()[4:]]
        self.cos, self.sin = _phases(2048)

    def feed(self, x, past):
        start = past[0].shape[1]
        n = len(x)
        end = start + n
        mask = np.zeros((n, end), np.float32)
        if n > 1:
            mask[:, start:] = np.triu(np.full((n, n), -1e4, np.float32), 1)
        return dict(
            x=x,
            mask=mask,
            cos=self.cos[None, start:end, None],
            sin=self.sin[None, start:end, None],
            **dict(zip(self.keys, past)),
        )

    def __call__(self, x, past):
        values = self.session.run(None, self.feed(x, past))
        return values[0], values[1:]


def _calibrate(data):
    import onnx
    from onnx import TensorProto, helper

    graph = onnx.load(BASE)
    names = {
        n.input[0]: n.input[1][:-2]
        for n in graph.graph.node
        if n.op_type == "MatMul" and n.input[1].endswith("_W")
    }
    for key in names:
        graph.graph.output.append(
            helper.make_tensor_value_info(key, TensorProto.FLOAT, [None, None])
        )
    engine = _DynamicGlobal(graph.SerializeToString())
    del graph
    maxima = {}
    for idx in data.calibration:
        x = np.concatenate(data.sequence([idx]))
        activation = engine.session.run(list(names), engine.feed(x, _empty()))
        for key, values in zip(names.values(), activation, strict=True):
            maxima[key] = np.maximum(maxima.get(key, 0), abs(values).max(axis=0))
    return maxima


def _quantize(weights):
    scale = np.maximum(abs(weights).max(axis=0), 1e-8) / 127.0
    return np.rint(weights / scale).clip(-127, 127).astype(np.int8), scale


def _save(model, path):
    import onnx

    model.producer_name = "Shiro"
    model.doc_string = "Modified by Shiro from OpenMOSS for streaming speech. See licenses/Nano-NOTICE.txt"
    onnx.helper.set_model_props(model, {"author": "Shiro", "source_author": "OpenMOSS"})
    with tempfile.NamedTemporaryFile(dir=ROOT, suffix=".tmp", delete=False) as file:
        tmp = Path(file.name)
    try:
        onnx.checker.check_model(model)
        onnx.save(model, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def smooth_export(calibration, alpha=0.70, mlp=0.50, attention=0.55):
    """Move channel range from activations to weights before per-output INT8."""
    import onnx
    from onnx import helper, numpy_helper

    fp = onnx.load(BASE)
    weights = {
        w.name[:-2]: numpy_helper.to_array(w)
        for w in fp.graph.initializer
        if w.name.endswith("_W")
    }
    del fp
    model = onnx.load(QUANT)
    graph = model.graph
    params = {w.name: numpy_helper.to_array(w) for w in graph.initializer}
    if len(weights) != 48 or set(weights) != set(calibration):
        raise ValueError("Unsupported global graph")
    # Check that the reference includes the same fine-tuning delta as runs/fast.
    for key, w in weights.items():
        q, s = _quantize(w)
        if not np.array_equal(q, params[key + "_Q"]) or not np.array_equal(
            s, params[key + "_S"]
        ):
            raise ValueError(f"Different FP32 and INT8 checkpoints at {key}")
    nodes = []
    for i, node in enumerate(graph.node):
        if node.op_type == "DynamicQuantizeLinear":
            key = graph.node[i + 1].input[1][:-2]
            w = weights[key]
            exp = (
                mlp
                if key.endswith("fc_out")
                else attention
                if key.endswith("c_proj")
                else alpha
            )
            scale = np.maximum(calibration[key], 1e-6) ** exp / np.maximum(
                abs(w).max(axis=1), 1e-6
            ) ** (1.0 - exp)
            scale /= np.median(scale)
            previous = nodes[-1]
            if previous.op_type == "LayerNormalization":
                for name in previous.input[1:3]:
                    params[name] = params[name] / scale
            elif key.endswith("c_proj"):
                # Attention mixes time positions. Scaling V channels commutes
                # with that operation and does not change Q or K.
                prev = key.replace("c_proj", "c_attn")
                for tag in ("_S", ".bias"):
                    value = params[prev + tag].copy()
                    value[-len(scale) :] /= scale
                    params[prev + tag] = value
            elif key.endswith("fc_out") and previous.op_type == "FastGelu":
                name = key + "_smooth"
                params[name] = 1 / scale
                nodes.append(
                    helper.make_node("Mul", [node.input[0], name], [name + "_x"])
                )
                node.input[0] = name + "_x"
            else:
                raise ValueError(f"Unexpected activation {key}")
            params[key + "_Q"], params[key + "_S"] = _quantize(w * scale[:, None])
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.initializer[:]
    graph.initializer.extend(
        numpy_helper.from_array(value, key) for key, value in params.items()
    )
    _save(model, SMOOTH)


def shared_export():
    """Fuse each original attention block and expose in-place, per-stream KV."""

    import onnx
    from onnx import TensorProto as T
    from onnx import helper as h
    from onnx import numpy_helper

    model = onnx.load(SMOOTH)
    graph = model.graph
    params = {i.name: i for i in graph.initializer}
    params["packed_shape"] = numpy_helper.from_array(
        np.array([1, -1, 2304], np.int64), "packed_shape"
    )
    inputs = [
        graph.input[0],
        h.make_tensor_value_info("end", T.INT32, [1]),
        h.make_tensor_value_info("capacity", T.INT32, [1]),
        h.make_tensor_value_info("cos", T.FLOAT, ["window", 32]),
        h.make_tensor_value_info("sin", T.FLOAT, ["window", 32]),
    ]
    outputs = [graph.output[0]]
    for layer in range(12):
        for prefix, result in (("k", "key"), ("v", "val")):
            shape = [1, 12, "window", 64]
            inputs.append(h.make_tensor_value_info(f"{prefix}{layer}", T.FLOAT, shape))
            outputs.append(h.make_tensor_value_info(f"{result}{layer}", T.FLOAT, shape))
    del graph.input[:]
    graph.input.extend(inputs)
    del graph.output[:]
    graph.output.extend(outputs)
    ops = []
    layer = 0
    skip = 0
    for j, node in enumerate(graph.node):
        if j < skip:
            continue
        if node.op_type == "Split":
            # The trusted source builds interleaved RoPE, causal masking,
            # old/new concatenation and a final transpose between these nodes.
            block = graph.node[j : j + 30]
            if (
                len(block) != 30
                or block[-1].op_type != "Reshape"
                or block[20].input[0] != f"k{layer}"
                or block[21].input[0] != f"v{layer}"
                or block[-2].op_type != "Transpose"
            ):
                raise ValueError("Unsupported global attention layout")
            packed = f"packed_{layer}"
            ops.append(
                h.make_node("Reshape", [node.input[0], "packed_shape"], [packed])
            )
            ops.append(
                h.make_node(
                    "GroupQueryAttention",
                    [
                        packed,
                        "",
                        "",
                        f"k{layer}",
                        f"v{layer}",
                        "end",
                        "capacity",
                        "cos",
                        "sin",
                    ],
                    [block[-2].output[0], f"key{layer}", f"val{layer}"],
                    domain="com.microsoft",
                    num_heads=12,
                    kv_num_heads=12,
                    rotary_interleaved=1,
                    do_rotary=1,
                )
            )
            layer += 1
            skip = j + 29
        elif node.op_type == "Identity" and node.output[0] != "hidden":
            continue
        elif node.op_type == "DynamicQuantizeLinear":
            group = graph.node[j : j + 6]
            if [n.op_type for n in group] != [
                "DynamicQuantizeLinear",
                "MatMulInteger",
                "Cast",
                "Mul",
                "Mul",
                "Add",
            ]:
                raise ValueError("Unsupported dynamic quantization layout")
            quant = group[1].input
            ops.append(
                h.make_node(
                    "DynamicQuantizeMatMul",
                    [
                        node.input[0],
                        quant[1],
                        group[3].input[1],
                        quant[3],
                        group[5].input[1],
                    ],
                    group[5].output,
                    domain="com.microsoft",
                )
            )
            skip = j + 6
        else:
            ops.append(node)
    if layer != 12:
        raise ValueError("Missing global layers")
    del graph.node[:]
    graph.node.extend(ops)
    used = {key for n in ops for key in n.input}
    del graph.initializer[:]
    graph.initializer.extend(p for key, p in params.items() if key in used)
    _save(model, SHARED)


def _head():
    """Only the stop logits and first codebook, before random sampling."""
    import onnx
    from onnx import TensorProto as T
    from onnx import helper as h

    model = onnx.load(FAST / "local.onnx")
    graph = model.graph
    stop = next(n.output[0] for n in graph.node if "end_W" in n.input)
    index = next(i for i, n in enumerate(graph.node) if "head0_Q" in n.input)
    logits = graph.node[index + 3].output[0]
    keep = {stop, logits}
    nodes = []
    for n in reversed(graph.node):
        if keep.intersection(n.output):
            keep.update(n.input)
            nodes.append(n)
    trimmed = h.make_graph(
        nodes[::-1],
        "local_head",
        [i for i in graph.input if i.name in keep],
        [
            h.make_tensor_value_info(stop, T.FLOAT, [1, 2]),
            h.make_tensor_value_info(logits, T.FLOAT, [1, 1024]),
        ],
        [i for i in graph.initializer if i.name in keep],
    )
    probe = h.make_model(
        trimmed, opset_imports=model.opset_import, ir_version=model.ir_version
    )
    return _session(probe.SerializeToString())


def _logp(x, temperature=1.0):
    x = x.astype(np.float64) / temperature
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def _predict(head, hidden):
    stop, logits = zip(
        *(head.run(None, {"hidden": h[None]}) for h in hidden), strict=True
    )
    return np.exp(_logp(np.concatenate(stop)))[:, 1], _logp(np.concatenate(logits), 0.8)


def _quality(actual, reference, head):
    stop, q = _predict(head, actual)
    true_stop, p = _predict(head, reference)
    cosine = (actual * reference).sum(1) / (
        np.linalg.norm(actual, axis=1) * np.linalg.norm(reference, axis=1)
    )
    kl = (np.exp(p) * (p - q)).sum(axis=1)
    metrics = {
        "relative_l2": np.linalg.norm(actual - reference) / np.linalg.norm(reference),
        "mean_cosine": cosine.mean(),
        "p01_cosine": np.percentile(cosine, 1),
        "mean_kl": kl.mean(),
        "p95_kl": np.percentile(kl, 95),
        "top1": (q.argmax(1) == p.argmax(1)).mean(),
        "stop_mae": abs(stop - true_stop).mean(),
        "stop_max": abs(stop - true_stop).max(),
    }
    return {key: round(float(v), 7) for key, v in metrics.items()}


def _stats(samples):
    return {
        name: round(float(value), 3)
        for name, value in zip(
            ("p50", "p95", "maximum"),
            np.percentile(samples, [50, 95, 100]),
            strict=True,
        )
    }


def _trace(engine, seq):
    prefix, text, rows = seq
    start = time.perf_counter()
    _, past = engine(prefix, _empty())
    prefill = time.perf_counter()
    last, past = engine(text, past)
    prompt = time.perf_counter()
    results = [last]
    dt = []
    for x in rows:
        tick = time.perf_counter()
        hidden, past = engine(x[None], past)
        dt.append(1000 * (time.perf_counter() - tick))
        results.append(hidden)
    return np.concatenate(results), {
        "prefix_ms": round(1000 * (prefill - start), 2),
        "text_ms": round(1000 * (prompt - prefill), 2),
        "step_ms": _stats(dt),
        "first_32_ms": _stats(dt[:32]),
        "last_32_ms": _stats(dt[-32:]),
    }


def evaluate(data, threads, shared=SHARED):
    """Teacher forcing separates global errors from divergent sampled histories."""
    head = _head()
    cases = [[i] for i in data.valid] + [data.valid[:5]]
    refs = []
    report = {}
    for mode, path in (
        ("fp32", BASE),
        ("int8", QUANT),
        ("smooth", SMOOTH),
        ("shared", shared),
    ):
        engine = (
            SharedGlobal(path, threads, 1024)
            if mode == "shared"
            else _DynamicGlobal(path, threads)
        )
        results = []
        for ids in cases:
            sequence = data.sequence(ids)
            y, timing = _trace(engine, sequence)
            results.append(y)
        if mode == "fp32":
            refs = results
        # The last stress case reuses five validation sequences. Report it
        # separately, so the ordinary validation aggregate has no duplication.
        report[mode] = {
            "bytes": path.stat().st_size,
            "validation": _quality(
                np.concatenate(results[:-1]), np.concatenate(refs[:-1]), head
            ),
            "stress": _quality(results[-1], refs[-1], head),
            "stress_timing": timing,
        }
        print(mode, report[mode], flush=True)
        del engine
    return {
        "threads": threads,
        "shared_model": shared.name,
        "ort": ort.__version__,
        "validation_utterances": len(data.valid),
        "validation_positions": sum(map(len, refs[:-1])),
        "stress_text_rows": len(sequence[1]),
        "stress_audio_frames": len(sequence[2]),
        "runs": report,
    }


def _timed(fn, measurements):
    def call(*args, **kwargs):
        t = time.perf_counter()
        result = fn(*args, **kwargs)
        measurements.append(1000 * (time.perf_counter() - t))
        return result

    return call


def voice_timings(threads, limit, shared=SHARED):
    """Run the actual in-memory FastNano generator. Never play or persist audio."""
    from shira.fast_nano import FastNano

    voice = FastNano(FAST, threads=threads, local_threads=1)
    sentence = (
        "Пока идёт дождь, я проверю расписание и посмотрю, какие дела можно закончить сегодня. "
        "Если останется время, мы сможем вместе выбрать удобный маршрут для прогулки."
    )
    ordinary = voice._step
    local = voice.l.run
    report = {}
    for mode in ("int8", "smooth", "shared"):
        voice.reset()
        if mode == "smooth":
            voice.g = _session(SMOOTH, threads)
            voice._step = ordinary
        elif mode == "shared":
            SharedGlobal(shared, threads=threads, capacity=1024).attach(voice)
        voice.prepare()
        global_ms = []
        local_ms = []
        voice._step = _timed(voice._step, global_ms)
        voice.l.run = _timed(local, local_ms)
        begin = time.perf_counter()
        stream = voice.frames(sentence, limit=limit, first=1, batch=3, seed=17)
        first = next(stream)
        ttfa = 1000 * (time.perf_counter() - begin)
        samples = len(first) + sum(len(chunk) for chunk in stream)
        elapsed = time.perf_counter() - begin
        result = {
            "frames": samples // 1280,
            "text_rows": len(voice.spm.encode(sentence)) + len(voice.suffix) + 1,
            "ttfa_ms": round(ttfa, 2),
            "text_ms": round(global_ms[0], 2),
            "global_step_ms": _stats(global_ms[1:]),
            "local_step_ms": _stats(local_ms),
            "rtf": round(elapsed / (samples / 16000), 4),
        }
        print(mode, result, flush=True)
        report[mode] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--voice", action="store_true")
    parser.add_argument("--shared", type=Path, default=SHARED)
    parser.add_argument("--threads", type=int, default=1, choices=(1, 2))
    parser.add_argument("--limit", type=int, default=80)
    args = parser.parse_args()
    if args.voice and args.limit < 2:
        parser.error("Voice timing requires at least two frames")
    if not any((args.build, args.evaluate, args.voice)):
        parser.error("Select --build, --evaluate or --voice")
    ROOT.mkdir(exist_ok=True, parents=True)
    if args.build:
        calibration = _calibrate(_Corpus())
        smooth_export(calibration)
        shared_export()
        print(f"Exported {SMOOTH} and {SHARED}")
    if args.evaluate:
        report = evaluate(_Corpus(), args.threads, args.shared)
        (ROOT / f"quality-{args.threads}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if args.voice:
        report = voice_timings(args.threads, args.limit, args.shared)
        (ROOT / f"voice-{args.threads}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
