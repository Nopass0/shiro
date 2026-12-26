"""Export both Shiro mel students to self-contained CPU ONNX graphs.

Only safetensors is read. No torch import, execution of checkpoint code or
implicit conversion to reduced precision is needed at export or inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import onnx
from google.protobuf.message import DecodeError
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh
from safetensors.numpy import load

from shira.vocos import FORMAT as VOCOS_FORMAT
from shira.vocos import RADIUS

FORMAT = "shiro-mel-1"
DEFAULT = Path("runs/pod/mel2/step7600.safetensors")
OUT = Path("runs/mel2")
CONV = "conv"
MAX_SIZE = 256 << 20
DILATIONS = (1, 2, 4, 8, 1)


def checkpoint(path, sha256=None):
    """Read one bounded immutable copy and reject incompatible configurations."""
    path = Path(path)
    if path.suffix.lower() != ".safetensors" or not path.is_file() or path.is_symlink():
        raise ValueError("expected a regular .safetensors file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_SIZE + 1)
    digest = hashlib.sha256(raw).hexdigest()
    if sha256 is not None and sha256.lower() != digest:
        raise ValueError("checkpoint SHA-256 mismatch")
    size = int.from_bytes(raw[:8], "little")
    if not (1 <= size <= (1 << 20) and 8 + size < len(raw) <= MAX_SIZE):
        raise ValueError("invalid safetensors size")
    try:
        meta = json.loads(raw[8 : 8 + size])["__metadata__"]
        cfg = json.loads(meta["config"])
        if not isinstance(cfg, dict) or cfg.keys() - {
            "width",
            "depth",
            "residual",
            "acting",
            "melody",
        }:
            raise ValueError
        w, d, r = (
            cfg.get("width", 192),
            cfg.get("depth", 10),
            cfg.get("residual", False),
        )
        if (
            type(w) is not int
            or not 4 <= w <= 1024
            or w % 4
            or type(d) is not int
            or not 1 <= d <= 64
            or type(r) is not bool
            or type(cfg.get("acting", False)) is not bool
            or type(cfg.get("melody", False)) is not bool
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("unsupported mel configuration") from exc
    weights = load(raw)
    for a in weights.values():
        if a.dtype not in (np.float16, np.float32) or not np.isfinite(a).all():
            raise ValueError("expected finite FP16 or FP32 weights")
    clean = {"width": w, "depth": d, "residual": r}
    if cfg.get("acting"):
        clean["acting"] = True
    if cfg.get("melody"):
        clean["melody"] = True
    return weights, clean, digest


class _Graph:
    """One example per call. Flatten frame and batch axes for packed CPU GEMMs."""

    def __init__(self, weights, cfg, used, conv):
        self.weights = weights
        self.used = used
        self.controls = 10 if cfg.get("acting") else 4
        self.melody = cfg.get("melody", False)
        self.w = cfg["width"]
        self.depth = cfg["depth"]
        self.residual = cfg["residual"]
        self.conv = conv
        self.nodes = []
        self.initializers = []
        self.constants = {}

    def op(self, kind, *args, name=None, **kw):
        key = name or "v" + str(len(self.nodes))
        self.nodes.append(h.make_node(kind, args, [key], name=kind + "_" + key, **kw))
        return key

    def const(self, value):
        if isinstance(value, list):
            value = tuple(value)
        cache_key = (type(value), value)
        if cache_key not in self.constants:
            name = "c" + str(len(self.constants))
            a = np.asarray(
                value, dtype=np.float32 if type(value) is float else np.int64
            )
            self.initializers.append(nh.from_array(a, name))
            self.constants[cache_key] = name
        return self.constants[cache_key]

    def param(self, key, shape, transform=None):
        x = self.weights.get(key)
        if x is None or x.shape != shape:
            raise ValueError(f"invalid or missing tensor {key} (expected {shape})")
        self.used.add(key)
        if transform:
            x = transform(x)
        self.initializers.append(nh.from_array(x, key))
        # FP16 checkpoints are exact. ORT folds these casts at load time.
        return self.op("Cast", key, to=T.FLOAT) if x.dtype == np.float16 else key

    def shape(self, x, dims, name=None):
        return self.op("Reshape", x, self.const(dims), name=name)

    def norm(self, x, key):
        return self.op(
            "LayerNormalization",
            x,
            self.param(key + ".weight", (self.w,)),
            self.param(key + ".bias", (self.w,)),
            axis=-1,
            epsilon=1e-5,
        )

    def dense(self, x, key, in_dim=None, out=None, name=None):
        w = self.param(key + ".weight", (out or self.w, in_dim or self.w))
        b = self.param(key + ".bias", (out or self.w,))
        return self.op("Gemm", x, w, b, transB=1, name=name)

    def silu(self, x):
        return self.op("Mul", x, self.op("Sigmoid", x))

    def mix(self, x, key, d):
        """Three same-padding taps. Handle short sentences with real zero padding."""
        w = self.w
        op = self.op
        b = self.param(key + ".bias", (w,))
        if self.conv == "conv":
            kernel = self.param(key + ".weight", (w, w, 3))
            y = op("Transpose", self.shape(x, (1, -1, w)), perm=[0, 2, 1])
            y = op("Conv", y, kernel, b, dilations=[d], pads=[d, d], kernel_shape=[3])
            return self.shape(op("Transpose", y, perm=[0, 2, 1]), (-1, w))
        # Pack [t-d, t, t+d] as one row. This keeps time-major layout
        # throughout the entire stack, including the dilated convolutions.
        kernel = self.param(
            key + ".weight", (w, w, 3), lambda a: a.transpose(0, 2, 1).reshape(w, 3 * w)
        )
        padded = op("Pad", x, self.const((d, 0, d, 0)))
        left = op("Slice", padded, self.const((0,)), self.const((-2 * d,)))
        right = op("Slice", padded, self.const((2 * d,)), self.const((2**63 - 1,)))
        taps = op("Concat", left, x, right, axis=1)
        return op("Gemm", taps, kernel, b, transB=1)

    def block(self, x, key, d):
        a = self.norm(x, key + ".norm")
        a = self.mix(a, key + ".mix", d)
        z = self.silu(self.dense(a, key + ".expand", out=2 * self.w))
        return self.op("Add", x, self.dense(z, key + ".out", in_dim=2 * self.w))

    def attention(self, x, key):
        op, w = self.op, self.w
        qkv = self.dense(self.norm(x, key + ".norm"), key + ".qkv", out=3 * w)
        qkv = op("Transpose", self.shape(qkv, (-1, 3, 4, w // 4)), perm=[1, 2, 0, 3])
        q, k, v = (op("Gather", qkv, self.const(i), axis=0) for i in range(3))
        z = op("MatMul", q, op("Transpose", k, perm=[0, 2, 1]))
        scores = op("Softmax", op("Div", z, self.const((w // 4) ** 0.5)), axis=-1)
        y = op("Transpose", op("MatMul", scores, v), perm=[1, 0, 2])
        return op("Add", x, self.dense(self.shape(y, (-1, w)), key + ".mix"))

    def text(self):
        w = self.w
        ids = self.shape("ids", (-1,))
        emb = self.op("Gather", self.param("emb.weight", (80, w)), ids, axis=0)
        hints = self.dense(self.shape("hints", (-1, 12)), "hints", 12)
        style = self.dense("style", "style", self.controls)
        x = self.op("Add", self.op("Add", emb, hints), style)
        for k, d in enumerate((1, 1, 2, 0, 1, 2, 1)):
            key = f"enc.{k}"
            x = self.block(x, key, d) if d else self.attention(x, key)
        x = self.norm(x, "norm")
        self.shape(x, (1, -1, w), "features")
        y = self.dense(self.silu(self.dense(x, "timing.0")), "timing.2", out=1)
        self.shape(y, (1, -1), "duration")
        return (
            [
                ("ids", T.INT64, [1, "letters"]),
                ("hints", T.FLOAT, [1, "letters", 12]),
                ("style", T.FLOAT, [1, self.controls]),
            ],
            [
                ("features", T.FLOAT, [1, "letters", w]),
                ("duration", T.FLOAT, [1, "letters"]),
            ],
        )

    def prior(self):
        w = self.w
        # The batch size is exactly one. Gather rows directly instead of
        # expanding an int64 index to every column of each repeated row.
        x = self.op("Gather", "features", self.shape("indices", (-1,)), axis=1)
        both = self.op("Concat", x, "phase", axis=2)
        size = 2 * (w + 8)
        z = self.dense(self.shape(both, (-1, size)), "pair", size)
        for k, d in enumerate((1, 2, 4, 1)):
            z = self.block(z, f"mid.{k}", d)
        z = self.norm(z, "mid_norm")
        if self.melody:
            curve = self.dense(
                self.silu(self.dense(z, "contour.0")), "contour.2", out=4
            )
            pitch = self.op("Gather", curve, self.const([0]), axis=1)
            marks = self.op(
                "Mul", pitch, self.op("Cast", self.const([1, 2, 4, 8]), to=T.FLOAT)
            )
            signals = self.op(
                "Concat", curve, self.op("Sin", marks), self.op("Cos", marks), axis=1
            )
            change = self.dense(self.silu(self.dense(signals, "tune.0", 12)), "tune.2")
            z = self.op("Add", z, change)
        self.shape(z, (1, -1, w), "context")
        self.shape(self.dense(z, "guess", out=200), (1, -1, 200), "prior")
        return (
            [
                ("features", T.FLOAT, [1, "letters", w]),
                ("indices", T.INT64, [1, "frames"]),
                ("phase", T.FLOAT, [1, "frames", 8]),
            ],
            [
                ("context", T.FLOAT, [1, "pairs", w]),
                ("prior", T.FLOAT, [1, "pairs", 200]),
            ],
        )

    def flow(self):
        op, w = self.op, self.w
        t = self.shape("time", (1, 1))
        x = self.shape("state", (-1, 200))
        cond = self.shape("context", (-1, w))
        phase = op("Mul", t, self.param("freq", (8,)))
        phases = op("Concat", op("Cos", phase), op("Sin", phase), axis=1)
        y = self.dense(self.silu(self.dense(phases, "time.0", 16)), "time.2")
        if self.residual:
            u = op("Sub", self.const(1.0), t)
            d = op("Add", op("Mul", t, t), op("Mul", u, u))
            den = op("Sqrt", d)
            pos = op("Add", y, self.dense(op("Div", x, den), "noise", 200))
            z = op("Add", cond, pos)
        else:
            z = op("Add", op("Add", cond, y), self.dense(x, "noise", 200))
        start = z
        for k in range(self.depth):
            if self.residual and k and k % 3 == 0:
                z = op("Add", z, self.dense(start, f"reinject.{k // 3 - 1}"))
            z = self.block(z, f"flow.{k}", DILATIONS[k % len(DILATIONS)])
        v = self.dense(self.norm(z, "velocity.0"), "velocity.1", out=200)
        if self.residual:
            scale = op(
                "Div", op("Sub", op("Mul", self.const(2.0), t), self.const(1.0)), d
            )
            v = op("Add", op("Mul", scale, x), op("Div", v, den))
        self.shape(v, (1, -1, 200), "velocity")
        return (
            [
                ("context", T.FLOAT, [1, "pairs", w]),
                ("state", T.FLOAT, [1, "pairs", 200]),
                ("time", T.FLOAT, [1, 1, 1]),
            ],
            [("velocity", T.FLOAT, [1, "pairs", 200])],
        )

    def build(self, name, digest):
        inputs, outputs = getattr(self, name)()
        graph = h.make_graph(
            self.nodes,
            "shiro_mel_" + name,
            [h.make_tensor_value_info(*p) for p in inputs],
            [h.make_tensor_value_info(*p) for p in outputs],
            initializer=self.initializers,
        )
        model = h.make_model(
            graph,
            producer_name="Shiro",
            ir_version=9,
            opset_imports=[h.make_opsetid("", 17)],
        )
        radius = sum(DILATIONS[k % len(DILATIONS)] for k in range(self.depth))
        h.set_model_props(
            model,
            {
                "shiro.mel": FORMAT,
                "part": name,
                "source_sha256": digest,
                "controls": str(self.controls),
                "width": str(self.w),
                "depth": str(self.depth),
                "residual": str(int(self.residual)),
                "flow_radius": str(radius),
                "mix": self.conv,
            },
        )
        onnx.checker.check_model(model, full_check=True)
        return model.SerializeToString()


def build(path, *, sha256=None, conv=CONV):
    if conv not in ("taps", "conv"):
        raise ValueError("unknown convolution representation")
    weights, cfg, digest = checkpoint(path, sha256)
    used = set()
    result = {}
    for name in ("text", "prior", "flow"):
        result[name + ".onnx"] = _Graph(weights, cfg, used, conv).build(name, digest)
    if used != set(weights):
        raise ValueError("unexpected weights in checkpoint")
    return result


def _vocoder_path(path):
    """Check the local companion graph without resolving ONNX external files."""
    path = Path(path).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != ".onnx":
        raise ValueError("expected a Vocos ONNX file")
    with path.open("rb") as f:
        data = f.read(MAX_SIZE + 1)
    if len(data) > MAX_SIZE:
        raise ValueError("unexpected Vocos graph size")
    try:
        model = onnx.load_model_from_string(data)
    except DecodeError as exc:
        raise ValueError("invalid Vocos graph") from exc
    meta = {p.key: p.value for p in model.metadata_props}
    if (
        meta.get("shiro.vocos") != VOCOS_FORMAT
        or meta.get("radius") != str(RADIUS)
        or [i.name for i in model.graph.input] != ["mel"]
        or {o.name for o in model.graph.output} != {"polar", "window"}
        or any(t.external_data for t in model.graph.initializer)
    ):
        raise ValueError("expected a self-contained Shiro Vocos graph")
    return path


def export(model=DEFAULT, out=OUT, *, vocos=None, sha256=None, conv=CONV):
    """Write only new files. Roll back this call's files on failure."""
    payload = build(model, sha256=sha256, conv=conv)
    out = Path(out)
    if out.is_symlink():
        raise ValueError("refusing symlink as output directory")
    if vocos is not None:
        vocos = _vocoder_path(vocos)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    try:
        for name, data in payload.items():
            p = out / name
            with p.open("xb") as f:
                written.append(p)
                f.write(data)
        if vocos is not None:
            link = out / "vocos.onnx"
            link.symlink_to(os.path.relpath(vocos, out.resolve()))
            written.append(link)
        return {
            p.name: {
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in written
        }
    except BaseException:
        for p in written:
            p.unlink(missing_ok=True)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--sha256", help="expected local safetensors digest")
    p.add_argument("--vocos", type=Path, help="link an existing Vocos model")
    p.add_argument("--conv", choices=["conv", "taps"], default=CONV)
    args = p.parse_args()
    print(json.dumps(export(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
