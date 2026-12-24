"""Compile the bidirectional denoiser into a single Q4/Q8 ONNX graph.

Prompt K/V reuse is optional. The exact path supplies zero cached positions.
Embeddings are a separate mmap array, so only referenced rows are paged in.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto as T
from onnx import helper as oh
from onnx import numpy_helper as nh

from shira.diffusion import (
    DEPTH,
    FF,
    HD,
    KH,
    QH,
    Adapter,
    D,
    base_io,
    load_layers,
    verify_base,
)


class Graph:
    def __init__(self, bits, block, accuracy, asymmetric):
        self.bits, self.block, self.accuracy, self.asymmetric = (
            bits,
            block,
            accuracy,
            asymmetric,
        )
        self.nodes = []
        self.init = []
        self.serial = 0

    def name(self):
        self.serial += 1
        return "v" + str(self.serial)

    def array(self, v):
        name = self.name()
        self.init.append(nh.from_array(np.asarray(v), name))
        return name

    def add(self, op, *inputs, count=1, name=None, **attrs):
        outputs = [name] if name else [self.name() for _ in range(count)]
        self.nodes.append(oh.make_node(op, list(inputs), outputs, **attrs))
        return outputs[0] if count == 1 else outputs

    def rms(self, x, w):
        power = self.add("Mul", x, x)
        var = self.add("ReduceMean", power, axes=[-1], keepdims=1)
        scale = self.add("Sqrt", self.add("Add", var, self.array(np.float32(1.0e-6))))
        return self.add("Mul", self.add("Div", x, scale), self.array(w.float().numpy()))

    def proj(self, x, weight, bits=None):
        from onnxruntime.capi import _pybind_state as ort

        bits = bits or self.bits
        N, K = tuple(weight.shape)
        block = self.block
        assert K % block == 0
        kblocks = K // block
        packed = np.empty((N, kblocks, block * bits // 8), dtype=np.uint8)
        scales = np.empty((N, kblocks), np.float32)
        zp = np.zeros((N, (kblocks * bits + 7) // 8), np.uint8)
        fun = ort.quantize_matmul_4bits if bits == 4 else ort.quantize_matmul_8bits
        fun(
            packed,
            np.ascontiguousarray(weight.float().numpy().T),
            scales,
            zp,
            block,
            N,
            K,
            not self.asymmetric,
        )
        params = [self.array(packed), self.array(scales)]
        if self.asymmetric:
            params.append(self.array(zp))
        return self.add(
            "MatMulNBits",
            x,
            *params,
            domain="com.microsoft",
            K=K,
            N=N,
            bits=bits,
            block_size=block,
            accuracy_level=self.accuracy,
        )

    def view(self, x, shape):
        return self.add("Reshape", x, self.array(np.asarray(shape, dtype=np.int64)))

    def split(self, x, sizes, axis=-1):
        return self.add(
            "Split",
            x,
            self.array(np.asarray(sizes, dtype=np.int64)),
            axis=axis,
            count=len(sizes),
        )

    def rope(self, x):
        a, b = self.split(x, [HD // 2] * 2)
        rot = self.add("Concat", self.add("Neg", b), a, axis=-1)
        return self.add("Add", self.add("Mul", x, "cos"), self.add("Mul", rot, "sin"))

    def layer(self, x, w, i):
        h = self.proj(self.rms(x, w["pre"]), w["qkv"])
        q, k, v = self.split(h, [HD * QH, HD * KH, HD * KH])

        def heads(z, n):
            return self.add("Transpose", self.view(z, [-1, n, HD]), perm=[1, 0, 2])

        q = self.rope(self.rms(heads(q, QH), w["qn"]))
        k = self.rope(self.rms(heads(k, KH), w["kn"]))
        v = heads(v, KH)
        pair = self.add(
            "Concat", *[self.view(t, [1, 1, KH, -1, HD]) for t in (k, v)], axis=1
        )
        layer = self.add("Gather", "past", self.array(np.int64(i)), axis=0)

        def context(x, j):
            cache = self.add("Gather", layer, self.array(np.int64(j)), axis=0)
            return self.add("Concat", cache, x, axis=1)

        kk = context(k, 0)
        vv = context(v, 1)
        grouped = self.view(q, [KH, -1, HD])
        attn = self.add(
            "MatMul",
            self.add("Mul", grouped, self.array(np.float32(HD**-0.5))),
            self.add("Transpose", kk, perm=[0, 2, 1]),
        )
        a = self.add("MatMul", self.add("Softmax", attn, axis=-1), vv)
        flat = self.view(
            self.add("Transpose", self.view(a, [QH, -1, HD]), perm=[1, 0, 2]),
            [-1, HD * QH],
        )
        x = self.add("Add", x, self.proj(flat, w["out"]))
        g, u = self.split(self.proj(self.rms(x, w["post"]), w["gu"]), [FF, FF])
        silu = self.add("Mul", g, self.add("Sigmoid", g))
        return self.add("Add", x, self.proj(self.add("Mul", silu, u), w["down"])), pair

    def make(self, base, adapter):
        shape = lambda name, dims: oh.make_tensor_value_info(name, T.FLOAT, dims)
        inputs = [
            shape("hidden", ["S", D]),
            shape("cos", [1, "S", HD]),
            shape("sin", [1, "S", HD]),
            shape("past", [DEPTH, 2, KH, "P", HD]),
            oh.make_tensor_value_info("positions", T.INT64, ["M"]),
        ]
        x = "hidden"
        present = []
        for i, ws in enumerate(load_layers(base)):
            if adapter:
                adapter.merge(i, ws)
            x, kv = self.layer(x, ws, i)
            present.append(kv)
        emb, final = base_io(base)
        x = self.add("Gather", x, "positions", axis=0)
        logits = self.proj(self.rms(x, final), emb)
        self.add("Identity", logits, name="logits")
        self.add("Concat", *present, axis=0, name="present")
        outputs = [
            shape("logits", ["M", emb.shape[0]]),
            shape("present", [DEPTH, 2, KH, "S", HD]),
        ]
        graph = oh.make_graph(self.nodes, "ShiraMasked", inputs, outputs, self.init)
        return oh.make_model(
            graph,
            ir_version=9,
            producer_name="Shira",
            opset_imports=[
                oh.make_opsetid("", 17),
                oh.make_opsetid("com.microsoft", 1),
            ],
        )


def export(a):
    torch.set_num_threads(a.threads)
    a.out.mkdir(exist_ok=True, parents=True)
    verify_base(a.base)
    adapter = Adapter.open(a.adapter) if a.adapter else None
    emb, _ = base_io(a.base)
    data = np.lib.format.open_memmap(
        a.out / "embedding.npy", mode="w+", shape=tuple(emb.shape), dtype=np.int8
    )
    scales = []
    for i in range(0, len(emb), 8192):
        x = emb[i : i + 8192].float()
        s = x.abs().amax(dim=1, keepdim=True).clamp_min(1.0e-8) / 127
        data[i : i + 8192] = (x / s).round().to(torch.int8).numpy()
        scales.append(s.numpy())
    data.flush()
    del data
    np.save(a.out / "scale.npy", np.concatenate(scales, axis=0))
    shutil.copyfile(a.base / "tokenizer.json", a.out / "tokenizer.json")
    net = Graph(a.bits, a.block, a.accuracy, not a.symmetric).make(a.base, adapter)
    onnx.save_model(net, a.out / "text.onnx")
    onnx.checker.check_model(str(a.out / "text.onnx"))
    print("bytes", sum(x.stat().st_size for x in a.out.iterdir()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path(".local/q4"))
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--bits", type=int, choices=[4, 8], default=4)
    p.add_argument("--block", type=int, default=32)
    p.add_argument("--accuracy", type=int, default=4)
    p.add_argument("--symmetric", action="store_true")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--base", type=Path, default=Path("data/raw/dllm"))
    export(p.parse_args())
