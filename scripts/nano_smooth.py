"""Export an adapted or unadapted Acoustic network to the streaming INT8 graph."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper

from shira.nano_train_model import Acoustic

NOTICE = (
    "Modified by Shiro from OpenMOSS for streaming speech. See licenses/Nano-NOTICE.txt"
)


def _array(tensor):
    return tensor.detach().float().cpu().numpy()


class _Observer:
    """Collect per-input-channel maxima from the same model used for export."""

    def __init__(self, net):
        self.net = net
        self.norm = net.norm
        self.rotary = net.rotary
        self.maxima = {}

    def linear(self, x, name):
        current = x.abs().amax(dim=(0, 1))
        before = self.maxima.get(name)
        self.maxima[name] = (
            current if before is None else torch.maximum(before, current)
        )
        return self.net.linear(x, name)


def _calibrate(net, corpus, reference):
    """Sample two training examples per style. Never calibrate on validation rows."""
    observer = _Observer(net)
    with np.load(corpus, allow_pickle=False) as data:
        meta = json.loads(data["manifest"].tobytes())
        rows = meta["examples"]
        ref = next((i for i, row in enumerate(rows) if row[0] == reference), None)
        if ref is None:
            raise ValueError(f"Unknown voice reference {reference!r}")
        chosen = {}
        for i, (_, style, split, _) in enumerate(rows):
            if split == "train" and len(chosen.setdefault(style, [])) < 2:
                chosen[style].append(i)
        if not chosen:
            raise ValueError("No training rows available for calibration")
        codes = data[f"a{ref}"].astype(np.int64)
        prefix = [4] + meta["prefix"] + [6] + [8] * len(codes) + [7] + meta["after"]
        offset = 2 + len(meta["prefix"])
        for style, indices in chosen.items():
            for i in indices:
                prompt = prefix + rows[i][3] + meta["suffix"] + [6]
                frames = data[f"a{i}"].astype(np.int64)
                tokens = np.full((1, len(prompt) + len(frames), 17), 1024, np.int64)
                tokens[0, : len(prompt), 0] = prompt
                tokens[0, offset : offset + len(codes), 1:] = codes
                tokens[0, len(prompt) :, 0] = 9
                tokens[0, len(prompt) :, 1:] = frames
                # An older delta may have fewer styles than a newer corpus.
                style_index = (
                    style
                    if net.styles is not None and 0 <= style < len(net.styles)
                    else 0
                )
                x = net.embed(
                    torch.from_numpy(tokens).to(net.device),
                    torch.tensor([style_index], device=net.device),
                )
                Acoustic.hidden(observer, x)
    return {key: _array(value) for key, value in observer.maxima.items()}


def _weight(net, key):
    # load_deltas already merges adapters into params. Also support non-merged
    # residuals when the caller supplies a live Acoustic instance with layers.
    w = net.params[key + ".weight"].float()
    adapter = net.key(key)
    if adapter in net.layers:
        layer = net.layers[adapter]
        w = w + layer.b.float() @ layer.a.float()
    return _array(w).T


def _smooth(w, maxima, exponent):
    scale = np.maximum(maxima, 1e-6) ** exponent / np.maximum(
        abs(w).max(axis=1), 1e-6
    ) ** (1 - exponent)
    return scale / np.median(scale)


def _quantize(weights, bound, pairwise=False):
    scale = np.maximum(abs(weights).max(0), 1e-8) / bound
    if pairwise:
        # AVX2 VPMADDUBSW saturates each adjacent pair before widening.
        # A sum bounded by 127 before rounding is bounded by 128 after
        # rounding. With uint8 input the worst case is 128 * 255 = 32640.
        pair = np.abs(weights[::2] + weights[1::2]).max(axis=0)
        scale = np.maximum(scale, pair / 127)
    q = np.rint(weights / scale).clip(-bound, bound).astype(np.int8)
    if pairwise and np.abs(q[::2].astype(np.int16) + q[1::2]).max() > 128:
        raise ValueError("Invalid adjacent INT8 weight pair")
    return q, scale


class _Graph:
    def __init__(self, net, maxima, reduced_range, pairwise):
        self.net = net
        self.maxima = maxima
        # Pairwise unsigned x signed products in AVX2 cannot saturate int16
        # when max |weight| = 63, since 2 * 255 * 63 = 32130.
        self.bound = 63 if reduced_range else 127
        self.pairwise = pairwise
        self.ops = []
        self.params = []
        self.zero = self.const("zero", np.int8(0))
        self.packed = self.const("packed", np.array([1, -1, 2304], np.int64))
        self.flat = self.const("flat", np.array([-1, 768], np.int64))
        self.last = self.const("last", np.array([-1], np.int64))

    def const(self, key, value):
        self.params.append(numpy_helper.from_array(np.asarray(value), key))
        return key

    def op(self, kind, *inputs, ms=False, outputs=None, **attrs):
        outputs = outputs or [f"op_{len(self.ops)}"]
        self.ops.append(
            h.make_node(
                kind, inputs, outputs, domain="com.microsoft" if ms else "", **attrs
            )
        )
        return outputs[0]

    def norm(self, x, key, scale=1.0, output=None):
        gamma, beta = [
            self.const(key + suffix, _array(self.net.params[key + suffix]) / scale)
            for suffix in (".weight", ".bias")
        ]
        return self.op(
            "LayerNormalization", x, gamma, beta, axis=-1, epsilon=1e-5, outputs=output
        )

    def matrix(self, name, alpha):
        w = _weight(self.net, name)
        scale = _smooth(w, self.maxima[name], alpha)
        q, s = _quantize(w * scale[:, None], self.bound, self.pairwise)
        bias = _array(self.net.params[name + ".bias"]).copy()
        return scale, q, s, bias

    def linear(self, x, name, params):
        _, q, s, bias = params
        return self.op(
            "DynamicQuantizeMatMul",
            x,
            self.const(name + "_Q", q),
            self.const(name + "_S", s),
            self.zero,
            self.const(name + ".bias", bias),
            ms=True,
        )

    def block(self, x, layer):
        key = f"transformer.h.{layer}."
        attn, proj, up, down = [
            key + suffix
            for suffix in ("attn.c_attn", "attn.c_proj", "mlp.fc_in", "mlp.fc_out")
        ]
        query = self.matrix(attn, 0.70)
        output = self.matrix(proj, 0.55)
        # Attn weights are independent of V. Fold the input scaling of
        # c_proj into the value channels of the preceding packed Q/K/V.
        for value in query[2:]:
            value[-768:] /= output[0]
        y = self.norm(x, key + "ln_1", query[0])
        qkv = self.op("Reshape", self.linear(y, attn, query), self.packed)
        z = self.op(
            "GroupQueryAttention",
            qkv,
            "",
            "",
            f"k{layer}",
            f"v{layer}",
            "end",
            "capacity",
            "cos",
            "sin",
            ms=True,
            num_heads=12,
            kv_num_heads=12,
            rotary_interleaved=1,
            do_rotary=1,
            outputs=[f"attention{layer}", f"key{layer}", f"val{layer}"],
        )
        z = self.op("Reshape", z, self.flat)
        x = self.op("Add", x, self.linear(z, proj, output))
        expand = self.matrix(up, 0.70)
        contract = self.matrix(down, 0.50)
        z = self.norm(x, key + "ln_2", expand[0])
        z = self.op("FastGelu", self.linear(z, up, expand), ms=True)
        z = self.op("Mul", z, self.const(down + "_smooth", 1 / contract[0]))
        return self.op("Add", x, self.linear(z, down, contract))

    def model(self):
        io = h.make_tensor_value_info
        inputs = [
            io("x", T.FLOAT, ["rows", 768]),
            io("end", T.INT32, [1]),
            io("capacity", T.INT32, [1]),
            io("cos", T.FLOAT, ["window", 32]),
            io("sin", T.FLOAT, ["window", 32]),
        ]
        outputs = [io("hidden", T.FLOAT, [1, 768])]
        x = "x"
        for layer in range(12):
            for name, result in (("k", "key"), ("v", "val")):
                shape = [1, 12, "window", 64]
                inputs.append(io(f"{name}{layer}", T.FLOAT, shape))
                outputs.append(io(f"{result}{layer}", T.FLOAT, shape))
            x = self.block(x, layer)
        self.norm(
            self.op("Gather", x, self.last, axis=0),
            "transformer.ln_f",
            output=["hidden"],
        )
        graph = h.make_graph(
            self.ops, "Shiro_shared_global", inputs, outputs, self.params
        )
        model = h.make_model(
            graph,
            producer_name="Shiro",
            doc_string=NOTICE,
            opset_imports=[h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)],
            ir_version=10,
        )
        h.set_model_props(
            model,
            {
                "author": "Shiro",
                "source_author": "OpenMOSS",
                "shiro.global": "shared-v1",
                "shiro.int8_bound": str(self.bound),
                "shiro.pairwise": str(int(self.pairwise)),
            },
        )
        return model


@torch.inference_mode()
def build_global(
    net,
    path,
    corpus=Path("data/raw/voice2/shiro.npz"),
    reference="studio-1-10",
    *,
    reduced_range=False,
    pairwise=False,
):
    """Create a shared-cache graph from whichever Acoustic parameters are loaded."""
    path = Path(path)
    if path.suffix != ".onnx":
        raise ValueError("Use an .onnx output file")
    training = net.training
    try:
        net.eval()
        maxima = _calibrate(net, corpus, reference)
        model = _Graph(net, maxima, reduced_range, pairwise).model()
    finally:
        net.train(training)
    onnx.checker.check_model(model)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".tmp", delete=False
    ) as output:
        tmp = Path(output.name)
    try:
        onnx.save(model, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path
