"""Export a SHA-256 pinned Charactr Vocos checkpoint for offline CPU playback."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

from shira.vocos import BINS, CHANNELS, FFT, FORMAT, HOP, LICENSE, RADIUS, Vocoder

REVISION = "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21"
SOURCE = "https://huggingface.co/charactr/vocos-mel-24khz"
URL = f"{SOURCE}/resolve/{REVISION}/pytorch_model.bin"
SIZE = 54_365_991
SHA256 = "97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a"
DEFAULT = Path("data/raw/f5/vocos.pt")
OUTPUT = Path("runs/mel/vocos.onnx")
PRECISION = "int16"
DEPTHWISE = "slices"


def _verified(path, download=False):
    if path.is_symlink():
        raise ValueError("expected a regular Vocos source file")
    save = download and not path.exists()
    if save:
        import urllib.request

        with urllib.request.urlopen(URL, timeout=180) as stream:
            data = stream.read(SIZE + 1)
    else:
        with path.open("rb") as stream:
            data = stream.read(SIZE + 1)
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Vocos checkpoint SHA-256 mismatch")
    if save:
        _write(path, data)
    return data


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("xb")
    try:
        with stream:
            stream.write(data)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def weights(path=DEFAULT, download=False):
    data = _verified(path, download)
    import torch

    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    return {name: tensor.numpy() for name, tensor in state.items()}


class _Graph:
    def __init__(self, state, precision, depthwise):
        self.state = state
        self.precision = precision
        self.depthwise = depthwise
        self.nodes = []
        self.initializers = []
        self.zero = self.const("axis0", [0])
        if precision == "uint8":
            self.point = self.const("uint8_center", np.uint8(128))
            self.offset = self.const("offset", np.float32(128))
            self.divisor = self.const("divisor", np.float32(127))
            self.floor = self.const("floor", np.float32(1e-8))
            self.axis = self.const("channels", [1])

    def const(self, name, value):
        self.initializers.append(nh.from_array(np.asarray(value), name))
        return name

    def op(self, kind, *args, name=None, **kw):
        key = name or "v" + str(len(self.nodes))
        self.nodes.append(h.make_node(kind, args, [key], name=kind + "_" + key, **kw))
        return key

    def parameter(self, name):
        return self.const(name, self.state[name])

    def matrix(self, name, w):
        if self.precision == "int16" and w.ndim == 2:
            # Pack only projection matrices in blocks of 128. All operands
            # below are constants, folded once by ORT. Runtime GEMMs use
            # float32 activations, with no quantizer at block boundaries.
            groups = w.reshape(-1, 128)
            scales = np.maximum(abs(groups).max(axis=1, keepdims=True), 1e-12) / 32767
            q = self.const(name, np.rint(groups / scales).astype(np.int16))
            unpacked = self.op(
                "Mul",
                self.op("Cast", q, to=T.FLOAT),
                self.const(name + ".scale", scales),
            )
            return self.op(
                "Reshape",
                unpacked,
                self.const(name + ".shape", np.asarray(w.shape, np.int64)),
            )
        if self.precision == "fp16":
            raw = self.const(name, w.astype(np.float16))
            return self.op("Cast", raw, to=T.FLOAT)
        return self.const(name, w)

    def norm(self, x, key):
        return self.op(
            "LayerNormalization",
            x,
            self.parameter(key + ".weight"),
            self.parameter(key + ".bias"),
            axis=-1,
            epsilon=1e-6,
        )

    def dense(self, x, key, quantize=True):
        name = key + ".weight"
        w = self.state[name]
        bias = self.parameter(key + ".bias")
        if not quantize or self.precision != "uint8":
            return self.op("Gemm", x, self.matrix(name, w), bias, transB=1)
        # Per-output-channel weights and per-frame activations. Unlike a
        # whole-block dynamic scale, this does not depend on chunk boundaries.
        op = self.op
        scale = np.maximum(np.max(abs(w), axis=1), 1e-8) / 127
        q = np.rint(w / scale[:, None]) + 128
        matrix = self.const(name, np.ascontiguousarray(q.T, dtype=np.uint8))
        row = op("ReduceMax", op("Abs", x), self.axis, keepdims=1)
        a = op("Div", op("Max", row, self.floor), self.divisor)
        values = op(
            "Cast", op("Add", op("Round", op("Div", x, a)), self.offset), to=T.UINT8
        )
        dot = op("MatMulInteger", values, matrix, self.point, self.point)
        prod = op("Mul", a, self.const(key + ".scale", scale))
        return op("Add", op("Mul", op("Cast", dot, to=T.FLOAT), prod), bias)

    def conv(self, x, key, groups):
        op = self.op
        bias = self.parameter(key + ".bias")
        name = key + ".weight"
        w = self.state[name]
        if groups > 1 and self.depthwise == "slices":
            pad = op("Pad", x, self.const(key + ".pad", [3, 0, 3, 0]))
            y = bias
            for j in range(7):
                start = self.const(key + ".start" + str(j), [j])
                end = self.const(key + ".end" + str(j), [j - 6 if j < 6 else 2**63 - 1])
                patch = op("Slice", pad, start, end, self.zero)
                coefficient = self.const(name + str(j), w[:, 0, j])
                y = op("Add", y, op("Mul", patch, coefficient))
            return y
        data = op("Unsqueeze", op("Transpose", x), self.zero)
        y = op("Conv", data, self.matrix(name, w), bias, pads=[3, 3], group=groups)
        return op("Transpose", op("Squeeze", y, self.zero))

    def model(self):
        op = self.op
        x = self.norm(self.conv("mel", "backbone.embed", 1), "backbone.norm")
        for i in range(8):
            p = f"backbone.convnext.{i}."
            y = self.norm(self.conv(x, p + "dwconv", 512), p + "norm")
            y = self.dense(op("Gelu", self.dense(y, p + "pwconv1")), p + "pwconv2")
            x = op("Add", x, op("Mul", self.parameter(p + "gamma"), y))
        x = self.norm(x, "backbone.final_layer_norm")
        head = self.dense(x, "head.out", quantize=False)
        op("Identity", head, name="polar")
        self.const("window", self.state["head.istft.window"])
        info = h.make_tensor_value_info
        graph = h.make_graph(
            self.nodes,
            FORMAT,
            [info("mel", T.FLOAT, ["frames", CHANNELS])],
            [
                info("polar", T.FLOAT, ["frames", 2 * BINS]),
                info("window", T.FLOAT, [FFT]),
            ],
            self.initializers,
        )
        model = h.make_model(
            graph,
            opset_imports=[h.make_opsetid("", 20)],
            ir_version=10,
            producer_name="Shiro",
            doc_string="Charactr Vocos. ONNX adaptation for Shiro.\n\n" + LICENSE,
        )
        h.set_model_props(
            model,
            {
                "shiro.vocos": FORMAT,
                "radius": str(RADIUS),
                "precision": self.precision,
                "depthwise": self.depthwise,
                "source": URL,
                "sha256": SHA256,
                "source_author": "Charactr Inc.",
                "license": "MIT",
                "paper": "Hubert Siuzdak, Vocos (2023), arXiv:2306.00814",
            },
        )
        onnx.checker.check_model(model)
        return model


def build(state, precision=PRECISION, depthwise=DEPTHWISE):
    if precision not in ("fp32", "fp16", "uint8", "int16") or depthwise not in (
        "conv",
        "slices",
    ):
        raise ValueError("unsupported Vocos graph configuration")
    return _Graph(state, precision, depthwise).model()


def export(
    path=DEFAULT,
    output=OUTPUT,
    *,
    download=False,
    precision=PRECISION,
    depthwise=DEPTHWISE,
):
    if output.exists() or output.is_symlink():
        raise FileExistsError("choose a fresh export path")
    model = build(weights(path, download), precision, depthwise)
    payload = model.SerializeToString()
    _write(output, payload)
    return hashlib.sha256(payload).hexdigest()


def _snr(reference, estimate):
    x, y = reference.astype(np.float64), estimate.astype(np.float64)
    return round(
        float(10 * np.log10(max(x @ x, 1e-20) / max((x - y) @ (x - y), 1e-20))), 3
    )


def measure(voc, mel, reference):
    """One CPU thread. Compare the continuous and chunked audio in memory."""
    start = time.thread_time_ns()
    wall = time.perf_counter_ns()
    pcm = voc.render(mel)
    full_wall = (time.perf_counter_ns() - wall) * 1e-6
    full = (time.thread_time_ns() - start) * 1e-6
    chunks, costs = [], []
    stream = voc.stream(mel)
    while True:
        t = time.thread_time_ns()
        block = next(stream, None)
        if block is None:
            break
        costs.append((time.thread_time_ns() - t) * 1e-6)
        chunks.append(block)
    joined = np.concatenate(chunks)
    if not (
        len(reference) == len(pcm) == len(joined) == (len(mel) - 1) * HOP
        and np.isfinite(joined).all()
        and np.isfinite(pcm).all()
    ):
        raise ValueError("invalid Vocos waveform")
    boundaries = np.cumsum(list(map(len, chunks)))[:-1]
    discrepancy = np.abs(joined - pcm)
    # Differences of adjacent samples at each seam, relative to the same
    # two samples from a full pass. No assumption that the voice is silent.
    jumps = np.abs(
        (joined[boundaries] - joined[boundaries - 1])
        - (pcm[boundaries] - pcm[boundaries - 1])
    )
    deficit = np.cumsum(costs[1:]) - boundaries / 24.0
    duration = len(pcm) / 24.0
    return {
        "samples": len(pcm),
        "blocks": len(chunks),
        "snr_db": _snr(reference, pcm),
        "peak_error": float(abs(reference - pcm).max()),
        "stream_snr_db": _snr(pcm, joined),
        "stream_peak_error": float(discrepancy.max()),
        "seam_error": float(np.max(jumps, initial=0)),
        "cpu_ms": round(full, 3),
        "wall_ms": round(full_wall, 3),
        "first_cpu_ms": round(costs[0], 3),
        "max_block_cpu_ms": round(max(costs), 3),
        "stream_cpu_ms": round(sum(costs), 3),
        "cpu_rtf": round(full / duration, 5),
        "stream_cpu_rtf": round(sum(costs) / duration, 5),
        "ideal_queue_deficit_ms": round(float(np.max(deficit, initial=0)), 3),
    }


def examples(path=DEFAULT):
    """Yield log mel and reference PCM for local, synthetic examples only."""
    import soundfile as sf
    import torch

    from shira.russian_flow import Voc

    if path.name != "vocos.pt":
        raise ValueError("benchmark expects weights named vocos.pt")
    _verified(path)
    torch.set_num_threads(1)
    reference = Voc(path.parent)
    rng = np.random.default_rng(834)
    files = [Path("runs/f5-c/n12.wav")] + [
        Path("assets/voice", k + ".wav")
        for k in (
            "hello",
            "confirm",
            "ambiguous",
            "aha_full",
            "interrupt",
            "missing",
            "guess",
        )
    ]
    with torch.inference_mode():
        for source in files:
            if not source.is_file():
                continue
            samples, rate = sf.read(source, dtype="float32")
            if rate != 24000 or samples.ndim != 1:
                raise ValueError("expected mono 24 kHz test clip")
            mel = reference.condition(torch.from_numpy(samples)).contiguous()
            yield source.stem, mel.numpy(), reference.render_batch(mel[None])[0].numpy()
            if source.stem == "n12":
                # Stress mild deviations from the training mel distribution.
                perturbed = (
                    mel
                    + torch.from_numpy(rng.standard_normal(mel.shape, dtype=np.float32))
                    * 0.12
                )
                yield (
                    "n12_noisy_mel",
                    perturbed.numpy(),
                    reference.render_batch(perturbed[None])[0].numpy(),
                )


def benchmark(model=OUTPUT, path=DEFAULT):
    import onnxruntime as ort

    voc = Vocoder(model)
    rows = {
        name: measure(voc, mel, reference) for name, mel, reference in examples(path)
    }
    if not rows:
        raise FileNotFoundError("no local Vocos evaluation examples")
    with model.open("rb") as reader:
        digest = hashlib.file_digest(reader, "sha256").hexdigest()
    return {
        "sha256": digest,
        "bytes": model.stat().st_size,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "threads": 1,
        "rows": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument(
        "--download",
        action="store_true",
        help="Only download the pinned Vocos file if missing",
    )
    p.add_argument("--precision", choices=("fp32", "fp16", "int16"), default=PRECISION)
    p.add_argument("--depthwise", choices=("conv", "slices"), default=DEPTHWISE)
    p.add_argument(
        "--benchmark",
        action="store_true",
        help="check an existing --out against the Torch reference",
    )
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.benchmark:
        if args.download:
            p.error("--benchmark is offline")
        result = json.dumps(
            benchmark(args.out, args.weights), indent=2, allow_nan=False
        )
        if args.report:
            _write(args.report, (result + "\n").encode())
        else:
            print(result)
        return
    if args.report:
        p.error("--report requires --benchmark")
    print(
        export(
            args.weights,
            args.out,
            download=args.download,
            precision=args.precision,
            depthwise=args.depthwise,
        )
    )


if __name__ == "__main__":
    main()
