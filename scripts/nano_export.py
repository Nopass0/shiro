"""Build local ONNX graphs for Shiro from a pinned OpenMOSS Nano checkpoint.

No network is needed if pytorch_model.bin and tokenizer.model are already present.
The export contains the selected speaker's codes only. It never imports remote code.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto as P
from onnx import helper as oh
from onnx import numpy_helper as nh

from shira.nano_train_model import DIM, HEADS, Acoustic, D, Examples, checkpoint


class Graph:
    def __init__(self, net, quantize=True):
        self.net = net
        self.nodes = []
        self.inputs = []
        self.outputs = []
        self.initializers = {}
        self.quantize = quantize

    def op(self, kind, *args, n=1, **attr):
        names = [f"v{len(self.nodes)}_{j}" for j in range(n)]
        self.nodes.append(oh.make_node(kind, args, names, **attr))
        return names[0] if n == 1 else names

    def var(self, name, shape, t=P.FLOAT):
        self.inputs.append(oh.make_tensor_value_info(name, t, shape))
        return name

    def result(self, x, name, shape, t=P.FLOAT):
        self.nodes.append(oh.make_node("Identity", [x], [name]))
        self.outputs.append(oh.make_tensor_value_info(name, t, shape))

    def const(self, value, name=None):
        value = np.asarray(value)
        if name is None:
            if value.size > 2000:
                raise ValueError("large unnamed constant")
            name = (
                "c"
                + hashlib.sha256(
                    value.dtype.str.encode()
                    + str(value.shape).encode()
                    + value.tobytes()
                ).hexdigest()[:16]
            )
        if name not in self.initializers:
            self.initializers[name] = nh.from_array(value, name)
        return name

    def f(self, value):
        return self.const(np.float32(value))

    def reshape(self, x, *dims):
        return self.op("Reshape", x, self.const(np.array(dims, np.int64)))

    def gather(self, x, i, axis=0):
        return self.op("Gather", x, self.const(np.int64(i)), axis=axis)

    def weight(self, name):
        return self.const(self.net.params[name], name)

    def ln(self, x, key):
        return self.op(
            "LayerNormalization",
            x,
            self.weight(key + ".weight"),
            self.weight(key + ".bias"),
            axis=-1,
            epsilon=1.0e-5,
        )

    def mat(self, x, key, w=None, quantize=None):
        """[T, in] * [in, out], per-channel symmetric weight quantization."""
        if w is None:
            w = self.net.params[key + ".weight"]
        q = self.quantize if quantize is None else quantize
        if not q:
            if key + "_W" not in self.initializers:
                self.const(np.asarray(w, dtype=np.float32).T.copy(), key + "_W")
            return self.op("MatMul", x, key + "_W")
        if key + "_Q" not in self.initializers:
            w = np.asarray(w, dtype=np.float32).copy()
            scale = np.maximum(np.abs(w).max(1), 1e-8) / 127.0
            self.const(np.rint(w / scale[:, None]).astype("i1").T.copy(), key + "_Q")
            self.const(scale, key + "_S")
        u, s, z = self.op("DynamicQuantizeLinear", x, n=3)
        y = self.op("MatMulInteger", u, key + "_Q", z, self.const(np.int8(0)))
        return self.op(
            "Mul", self.op("Cast", y, to=P.FLOAT), self.op("Mul", s, key + "_S")
        )

    def affine(self, x, key):
        return self.op("Add", self.mat(x, key), self.weight(key + ".bias"))

    def block(self, x, a, prefix):
        y = self.op(
            "Add", x, self.affine(self.reshape(a, -1, D), prefix + "attn.c_proj")
        )
        h = self.affine(self.ln(y, prefix + "ln_2"), prefix + "mlp.fc_in")
        h = self.op("FastGelu", h, domain="com.microsoft")
        return self.op("Add", y, self.affine(h, prefix + "mlp.fc_out"))

    def attend(self, q, k, v, mask=None):
        op = self.op
        scores = op(
            "MatMul", op("Mul", q, self.f(0.125)), op("Transpose", k, perm=[0, 2, 1])
        )
        if mask is not None:
            scores = op("Add", scores, mask)
        a = op("MatMul", op("Softmax", scores, axis=-1), v)
        return op("Transpose", a, perm=[1, 0, 2])

    def write(self, name, path):
        graph = oh.make_graph(
            self.nodes,
            name,
            self.inputs,
            self.outputs,
            list(self.initializers.values()),
        )
        model = oh.make_model(
            graph,
            producer_name="Shiro",
            opset_imports=[
                oh.make_opsetid("", 17),
                oh.make_opsetid("com.microsoft", 1),
            ],
            ir_version=10,
        )
        onnx.checker.check_model(model)
        onnx.save_model(model, path)


def build_global(net, path, quantize=True):
    """One graph for prefill, extension and decode. The input may have no past."""
    g = Graph(net, quantize)
    op = g.op
    x = g.var("x", ["t", D])
    mask = g.var("mask", ["t", "total"])
    cos = g.var("cos", [1, "t", 1, DIM // 2])
    sin = g.var("sin", [1, "t", 1, DIM // 2])
    states = []
    for i in range(12):
        key = f"transformer.h.{i}."
        h = g.affine(g.ln(x, key + "ln_1"), key + "attn.c_attn")
        # Apply interleaved-pair RoPE jointly to queries and keys.
        qk, v = op("Split", h, g.const([2 * D, D]), axis=-1, n=2)
        z = op(
            "Transpose", g.reshape(qk, -1, 2, HEADS, DIM // 2, 2), perm=[1, 0, 2, 3, 4]
        )
        e, o = g.gather(z, 0, 4), g.gather(z, 1, 4)
        a = op("Sub", op("Mul", e, cos), op("Mul", o, sin))
        b = op("Add", op("Mul", e, sin), op("Mul", o, cos))
        pair = op(
            "Concat", *[op("Unsqueeze", val, g.const([-1])) for val in (a, b)], axis=-1
        )
        z = op("Transpose", g.reshape(pair, 2, -1, HEADS, DIM), perm=[0, 2, 1, 3])
        q, k = g.gather(z, 0), g.gather(z, 1)
        v = op("Transpose", g.reshape(v, -1, HEADS, DIM), perm=[1, 0, 2])
        k, v = [
            op("Concat", g.var(name + str(i), [HEADS, "past", DIM]), val, axis=1)
            for name, val in (("k", k), ("v", v))
        ]
        states.extend([(k, "key" + str(i)), (v, "val" + str(i))])
        x = g.block(x, g.attend(q, k, v, mask), key)
    last = g.ln(g.reshape(g.gather(x, -1), 1, D), "transformer.ln_f")
    g.result(last, "hidden", [1, D])
    for carry, name in states:
        g.result(carry, name, [HEADS, "total", DIM])
    g.write("Shiro_streaming_global", path)


def code_vectors(net, j):
    """The only local layer receives the preceding symbol at each position.
    RoPE depends on the book index, never on global time or earlier symbols.
    """
    with torch.inference_mode():
        x = net.text[9:10] if j == 0 else net.audio[j - 1]
        p = "local_transformer.h.0."
        y = net.linear(net.norm(x, p + "ln_1"), p + "attn.c_attn").reshape(
            -1, 3, HEADS, DIM
        )
        c, s = net.rotary(j + 2)
        z = y[:, :2]
        a, b = z[..., ::2], z[..., 1::2]
        r = torch.stack((a * c[-1] - b * s[-1], a * s[-1] + b * c[-1]), -1).flatten(-2)
        return (
            torch.cat((r, y[:, 2:3], x.reshape(-1, 1, HEADS, DIM)), dim=1)
            .transpose(0, 1)
            .contiguous()
            .numpy()
        )


def sample(g, scores, seen, u, temperature, nucleus, penalty, topk):
    op = g.op
    probs = op(
        "Where",
        seen,
        op(
            "Where",
            op("Less", scores, g.f(0.0)),
            op("Mul", scores, penalty),
            op("Div", scores, penalty),
        ),
        scores,
    )
    best, index = op(
        "TopK", op("Div", probs, temperature), g.const([topk]), axis=-1, n=2
    )
    mass = op("Softmax", best, axis=-1)
    pre = op("CumSum", mass, g.const(np.int64(1)), exclusive=1)
    filt = op("Where", op("Less", pre, nucleus), best, g.f(-np.inf))
    cdf = op("CumSum", op("Softmax", filt, axis=-1), g.const(np.int64(1)))
    lower = op("Cast", op("Less", cdf, u), to=P.INT64)
    r = op("ReduceSum", lower, g.const([1]), keepdims=1)
    r = op("Min", r, g.const(np.int64(topk - 1)))
    return op("GatherElements", index, r, axis=1)


def build_local(net, path, quantize=True, compact=True, debug=False):
    g = Graph(net, quantize)
    op = g.op
    p = "local_transformer.h.0."
    h = g.var("hidden", [1, D])
    seen = g.var("seen", [16, 1, 1024], P.BOOL)
    random = g.var("random", [17])
    config = g.var("settings", [3])
    temperature, nucleus, penalty = (g.gather(config, i) for i in range(3))
    # The first token attends only to itself. No query or key is needed here.
    z = g.affine(g.ln(h, p + "ln_1"), p + "attn.c_attn")
    _, k, v = op("Split", z, n=3, axis=-1)
    k, v = (g.reshape(a, HEADS, 1, DIM) for a in (k, v))
    y = g.ln(g.block(h, v, p), "local_transformer.ln_f")
    stop = g.mat(y, "end", net.text[7:10:2], False)
    if debug:
        g.result(stop, "end", [1, 2])
    go = op(
        "LessOrEqual",
        g.gather(random, 0),
        g.gather(op("Softmax", stop, axis=-1), 1, axis=1),
    )
    g.result(go, "more", [1], P.BOOL)
    codes = []
    dtype = np.float16 if compact else np.float32
    for j in range(16):
        vec = g.const(code_vectors(net, j).astype(dtype), f"codes{j}")
        if j:
            vec = op("Gather", vec, g.reshape(codes[-1], 1), axis=1)
        if compact:
            vec = op("Cast", vec, to=P.FLOAT)
        q, key, val, x = [g.reshape(g.gather(vec, i), HEADS, 1, DIM) for i in range(4)]
        k, v = op("Concat", k, key, axis=1), op("Concat", v, val, axis=1)
        z = g.block(g.reshape(x, 1, D), g.attend(q, k, v), p)
        y = g.ln(z, "local_transformer.ln_f")
        scores = g.mat(y, f"head{j}", net.audio[j])
        if debug:
            g.result(scores, "scores" + str(j), [1, 1024])
        choice = sample(
            g,
            scores,
            g.gather(seen, j),
            g.gather(random, j + 1),
            temperature,
            nucleus,
            penalty,
            25,
        )
        codes.append(choice)
    g.result(op("Concat", *codes, axis=1), "codes", [1, 16], P.INT64)
    g.write("Shiro_book_lookup", path)


def save_tables(net, ds, path, compact=True):
    dt = np.float16 if compact else np.float32
    data = {
        "text": net.text.numpy().astype(dt),
        "audio": net.audio.numpy().astype(dt),
        "styles": np.zeros((3, D), np.float32)
        if net.styles is None
        else net.styles.detach().numpy(),
        "prefix": ds.before,
        "after": ds.after,
        "suffix": ds.suffix,
        "ref": ds.codes[ds.ref].astype("i2"),
    }
    np.savez(path, **data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("data/raw/moss"))
    p.add_argument("--corpus", type=Path, default=Path("data/raw/voice2/shiro.npz"))
    p.add_argument("--delta", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/fast"))
    p.add_argument("--codec", type=Path, default=Path("runs/codec/codec16.onnx"))
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--ref", default="studio-1-10")
    p.add_argument("--only", choices=["global", "local", "tables"])
    p.add_argument(
        "--shared",
        action="store_true",
        help="Use calibrated in-place KV and AVX2-safe weights",
    )
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if args.shared and (args.fp32 or args.debug):
        p.error("--shared requires a release INT8 export")
    torch.set_num_threads(args.threads)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    tokenizer = args.model / "tokenizer.model"
    if (
        hashlib.sha256(tokenizer.read_bytes()).hexdigest()
        != "c353ee1479b536bf414c1b247f5542b6607fb8ae91320e5af1781fee200fddff"
    ):
        raise ValueError("tokenizer checksum")
    net = Acoustic(checkpoint(args.model / "pytorch_model.bin"), rank=0)
    if args.delta:
        net.load_deltas(args.delta, args.alpha)
    if not args.only or args.only == "tables":
        save_tables(
            net, Examples(args.corpus, args.ref), out / "tables.npz", not args.fp32
        )
        shutil.copyfile(tokenizer, out / "tokenizer.model")
        if (
            args.codec.is_file()
            and args.codec.resolve() != (out / "codec16.onnx").resolve()
        ):
            shutil.copyfile(args.codec, out / "codec16.onnx")
    if not args.only or args.only == "global":
        if args.shared:
            from .nano_smooth import build_global as shared

            shared(net, out / "global.onnx", args.corpus, args.ref, pairwise=True)
        else:
            build_global(net, out / "global.onnx", not args.fp32)
    if not args.only or args.only == "local":
        if args.shared:
            from tempfile import TemporaryDirectory

            from .nano_accel import export

            with TemporaryDirectory(dir=out) as d:
                raw = Path(d) / "original.onnx"
                trimmed = Path(d) / "local.onnx"
                build_local(net, raw)
                export(raw, trimmed)
                trimmed.replace(out / "local.onnx")
        else:
            build_local(
                net, out / "local.onnx", not args.fp32, not args.fp32, args.debug
            )
    for file in out.iterdir():
        print(file, file.stat().st_size)


if __name__ == "__main__":
    main()
