"""Offline FP32 export of the local MOSS step decoder. No model downloads."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper, numpy_helper

from shira.codec import FORMAT, MODEL, SOURCE, STAGES, _fir

# Graph topology, ordering and tensor layouts below belong to this exact release.
SHARED = "moss_audio_tokenizer_decode_shared.data"
EXPECTED = {
    SOURCE: "9527c86a29e1837edec1f74db57d5eeaadb3a715af3382703566460afed25855",
    SHARED: "e69d52e0f4e84ca27850557ee54face46632d3a5a16c89bd246c7c408466dcad",
}


def _check_source(folder):
    for name, expected in EXPECTED.items():
        digest = hashlib.sha256()
        with (folder / name).open("rb") as src:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unsupported MOSS source or checksum mismatch: {name}")


def _tensor(name, dtype, shape):
    return helper.make_tensor_value_info(name, dtype, shape)


def _frequencies():
    """Evaluate the source's float32 Exp with the same CPU kernel once.

    Even a one-ulp difference here accumulates phase error on long utterances.
    """
    import onnxruntime as ort

    graph = helper.make_graph(
        [helper.make_node("Exp", ["x"], ["freq"])],
        "rotary_frequencies",
        [_tensor("x", T.FLOAT, [32])],
        [_tensor("freq", T.FLOAT, [32])],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        model.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    x = np.arange(32, dtype=np.float32) * np.float32(-2 * np.log(10000.0) / 64)
    return session.run(None, {"x": x})[0]


def _synthesis_matrix():
    # A single output projection produces 120 interleaved stereo samples.
    # A centered FIR with a 30-sample radius contributes to mono indices
    # -10..49 instead of only 0..39. Adjacent projections overlap by 20.
    i = np.arange(120)[:, None] - 3 * np.arange(-10, 50)[None, :] + 30
    return np.where((0 <= i) & (i <= 60), _fir()[i.clip(0, 60)], 0.0)


def _upsample(a, b, factor):
    """Fuse two projections with an intervening channel-to-time shuffle."""
    weights = a.astype(np.float64).reshape(len(a), -1, factor)
    result = weights.transpose(0, 2, 1) @ b.astype(np.float64)
    return result.reshape(len(a), -1)


class _Graph:
    def __init__(self):
        self.inputs = [_tensor("audio_codes", T.INT32, [1, "N", 16])]
        self.outputs = [_tensor("blocks", T.FLOAT, [1, "M", 60])]
        self.nodes = []
        self.weights = []

    def const(self, name, data):
        data = np.asarray(data)
        if data.dtype == np.float64:
            data = data.astype(np.float32)
        self.weights.append(numpy_helper.from_array(data, name))
        return name

    def op(self, op, *inputs, outputs=None, ms=False, **attrs):
        index = len(self.nodes)
        outputs = outputs or [f"x{index}"]
        node = helper.make_node(
            op,
            list(inputs),
            outputs,
            name=f"{op}_{index}",
            domain="com.microsoft" if ms else "",
            **attrs,
        )
        self.nodes.append(node)
        return outputs[0]

    def reshape(self, x, width):
        shape = self.const(
            f"shape_{width}_{len(self.nodes)}", np.array([1, -1, width], np.int64)
        )
        return self.op("Reshape", x, shape)

    def model(self):
        graph = helper.make_graph(
            self.nodes, FORMAT, self.inputs, self.outputs, self.weights
        )
        model = helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", 17),
                helper.make_opsetid("com.microsoft", 1),
            ],
            ir_version=8,
            producer_name="Shiro",
            doc_string="Modified by Shiro from OpenMOSS for streaming speech. See licenses/Nano-NOTICE.txt",
        )
        helper.set_model_props(
            model,
            {
                "author": "Shiro",
                "source_author": "OpenMOSS",
                "shiro.codec": FORMAT,
                "shiro.invfreq": ",".join(map(str, _frequencies())),
            },
        )
        return model


def _convert(source):
    weights = {t.name: numpy_helper.to_array(t) for t in source.initializer}

    def nodes(kind, prefix=""):
        return [
            node
            for node in source.node
            if node.op_type == kind and node.name.startswith(prefix)
        ]

    def matrices(prefix):
        return [weights[node.input[1]] for node in nodes("MatMul", prefix)]

    conv = nodes("Conv")
    tables = [weights[n.input[0]] for n in nodes("Gather") if n.input[0] in weights]
    projections_in = matrices("/input_proj")
    projections_out = matrices("/output_proj")
    qkv = matrices("/in_proj")
    attn_out = matrices("/out_proj")
    ffn = matrices("/ffn")
    norms = nodes("LayerNormalization")
    scales = [weights[node.input[0]] for node in nodes("Mul", "/layer_scale")]
    graph = _Graph()
    op, param = graph.op, graph.const

    def norm(x, i):
        gamma, beta = norms[i].input[1:3]
        return op(
            "LayerNormalization",
            x,
            param(f"scale{i}", weights[gamma]),
            param(f"bias{i}", weights[beta]),
            axis=-1,
            epsilon=1e-5,
        )

    # Concatenate codebooks, then gather all 16 vectors at once. A single
    # 128 -> 1024 projection replaces 16 channel projections, their sum,
    # the 512 -> 768 convolution, a time shuffle and the first input layer.
    indices = op(
        "Add", "audio_codes", param("offsets", np.arange(16, dtype=np.int32) * 1024)
    )
    vectors = op("Gather", param("tables", np.vstack(tables)), indices, axis=0)
    x = graph.reshape(vectors, 128)
    a = np.vstack([weights[node.input[1]][:, :, 0].T for node in conv[:16]])
    bias = sum(weights[node.input[2]].astype(np.float64) for node in conv[:16])
    b = weights[conv[-1].input[1]][:, :, 0].T
    b_bias = weights[conv[-1].input[2]].astype(np.float64).reshape(192, 4).T
    combined = _upsample(b, projections_in[0], 4)
    x = op("MatMul", x, param("input", a.astype(np.float64) @ combined))
    bias = bias @ combined + (b_bias @ projections_in[0]).ravel()
    x = graph.reshape(op("Add", x, param("input_bias", bias)), 256)

    layer = 0
    for stage, (_, depth, window) in enumerate(STAGES):
        if stage:
            w = _upsample(projections_out[stage - 1], projections_in[stage], 2)
            x = graph.reshape(op("MatMul", x, param(f"up{stage}", w)), 256)

        ends = [f"end{stage}", f"capacity{stage}"]
        phases = [f"cos{stage}", f"sin{stage}"]
        graph.inputs.extend(_tensor(name, T.INT32, [1]) for name in ends)
        graph.inputs.extend(
            _tensor(name, T.FLOAT, [f"L{stage}", 32]) for name in phases
        )
        for _ in range(depth):
            past = [f"k{layer}", f"v{layer}"]
            present = [f"K{layer}", f"V{layer}"]
            shape = [1, 4, f"P{stage}", 64]
            graph.inputs.extend(_tensor(name, T.FLOAT, shape) for name in past)
            graph.outputs.extend(_tensor(name, T.FLOAT, shape) for name in present)
            i = 2 * layer
            q = op("MatMul", norm(x, i), param(f"qkv{layer}", qkv[layer]))
            # Four query and four KV heads. This kernel performs ordinary
            # causal self-attention, including interleaved rotary embeddings.
            a = op(
                "GroupQueryAttention",
                q,
                "",
                "",
                *past,
                *ends,
                *phases,
                ms=True,
                num_heads=4,
                kv_num_heads=4,
                local_window_size=window,
                rotary_interleaved=1,
                do_rotary=1,
                outputs=[f"attention{layer}", *present],
            )
            v = op("MatMul", a, param(f"out{layer}", attn_out[layer] * scales[i]))
            x = op("Add", x, v)
            z = op("MatMul", norm(x, i + 1), param(f"ffn{i}", ffn[i]))
            z = op("Gelu", z, ms=True)
            v = op("MatMul", z, param(f"ffn{i + 1}", ffn[i + 1] * scales[i + 1]))
            x = op("Add", x, v)
            layer += 1

    stereo = projections_out[-1].astype(np.float64).reshape(256, 120, 2)
    projection = stereo.mean(axis=2) @ _synthesis_matrix()
    op("MatMul", x, param("synthesis", projection), outputs=["blocks"])
    return graph.model()


def export(folder=Path("data/raw/moss"), output=Path("runs/codec") / MODEL):
    folder, output = Path(folder), Path(output)
    if output.suffix != ".onnx" or output.resolve().parent == folder.resolve():
        raise ValueError("Use a separate output directory and an .onnx filename")
    _check_source(folder)
    model = _convert(onnx.load(folder / SOURCE).graph)
    onnx.checker.check_model(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output.parent, suffix=".tmp", delete=False
    ) as temp:
        staged = Path(temp.name)
    try:
        onnx.save(model, staged)
        os.replace(staged, output)
    finally:
        staged.unlink(missing_ok=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("data/raw/moss"))
    parser.add_argument("--output", type=Path, default=Path("runs/codec") / MODEL)
    args = parser.parse_args()
    path = export(args.folder, args.output)
    print(f"{path}  {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
