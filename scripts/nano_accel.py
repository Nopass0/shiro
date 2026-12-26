"""Offline CPU conversion for Shiro's exported MOSS Nano ONNX graphs.

INT8 weight bytes are shifted to UINT8 without re-quantizing. This avoids the
saturating unsigned x signed dot products used on some AVX2 processors. Only
the already exported graph is read. The input file is never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import numpy_helper as nh

NOTICE = (
    "Modified by Shiro from OpenMOSS for streaming speech. See licenses/Nano-NOTICE.txt"
)
LOCAL_QKV = "local_transformer.h.0.attn.c_attn"


def _shift(tensor):
    """INT8 q -> UINT8 q + 128 for all entries, including -128 and 127."""
    if tensor.data_type != T.INT8:
        raise ValueError("expected signed INT8 constants")
    a = nh.to_array(tensor)
    # Flipping the sign bit implements the offset without signed overflow.
    unsigned = np.bitwise_xor(a.view(np.uint8), np.uint8(128))
    tensor.CopyFrom(nh.from_array(np.asarray(unsigned), tensor.name))


def _kv_only(graph, params):
    """The first local query is unused. Its keys and values serve all 16 books."""
    node = next((n for n in graph.node if n.op_type == "Split"), None)
    if node is None or len(node.input) != 1 or len(node.output) != 3:
        raise ValueError("expected a three-way initial QKV split")
    active = {s for n in graph.node for s in n.input} | {s.name for s in graph.output}
    if node.output[0] in active:
        raise ValueError("the first query is still in use")
    bias = LOCAL_QKV + ".bias"
    if not any(
        n.op_type == "Add" and bias in n.input and node.input[0] in n.output
        for n in graph.node
    ):
        raise ValueError("unexpected initial projection")
    for key, shape in (("_Q", (768, 2304)), ("_S", (2304,)), (".bias", (2304,))):
        tensor = params[LOCAL_QKV + key]
        if tuple(tensor.dims) != shape:
            raise ValueError("unexpected local QKV dimensions")
        kv = np.ascontiguousarray(nh.to_array(tensor)[..., 768:])
        tensor.CopyFrom(nh.from_array(kv, tensor.name))
    del node.output[0]


def convert(model, *, unsigned=True, trim=True):
    """Modify a fresh in-memory export. Refuse unrelated ONNX topologies."""
    graph = model.graph
    inputs = [i.name for i in graph.input]
    outputs = [i.name for i in graph.output]
    local = inputs == ["hidden", "seen", "random", "settings"] and outputs == [
        "more",
        "codes",
    ]
    if not local and not (
        inputs[:5] == ["x", "end", "capacity", "cos", "sin"]
        and len(inputs) == 29
        and len(outputs) == 25
        and outputs[0] == "hidden"
    ):
        raise ValueError("expected a Shiro Local or shared-KV Global model")
    params = {t.name: t for t in graph.initializer}
    if any(t.data_location == T.EXTERNAL for t in params.values()):
        raise ValueError("expected a standalone ONNX file")
    weights = {name for name in params if name.endswith("_Q")}
    kind = "MatMulInteger" if local else "DynamicQuantizeMatMul"
    matrices = [n for n in graph.node if n.op_type == kind]
    if (
        len(matrices) != (68 if local else 48)
        or len(weights) != (20 if local else 48)
        or any(len(n.input) < 4 for n in matrices)
        or {n.input[1] for n in matrices} != weights
    ):
        raise ValueError("unexpected quantized operations")
    zeros = {n.input[3] for n in matrices}
    if (
        not zeros <= params.keys()
        or any(
            params[z].dims
            or params[z].data_type != T.INT8
            or nh.to_array(params[z]).item() != 0
            for z in zeros
        )
        or any(
            params[k].data_type != T.INT8 or len(params[k].dims) != 2 for k in weights
        )
    ):
        raise ValueError("expected symmetric INT8 matrices and scalar signed zero")
    for op in graph.node:
        for j, name in enumerate(op.input):
            if name in weights | zeros and (
                op.op_type != kind or j != (1 if name in weights else 3)
            ):
                raise ValueError(
                    "matrix or zero point is shared with an unsupported operation"
                )
    if local and trim:
        _kv_only(graph, params)
    if unsigned:
        for name in weights | zeros:
            _shift(params[name])
    model.producer_name = "Shiro"
    if NOTICE not in model.doc_string:
        model.doc_string = (model.doc_string + "\n" + NOTICE).strip()
    props = {p.key: p.value for p in model.metadata_props}
    props.update(
        author="Shiro",
        source_author="OpenMOSS",
        weight_format="u8_offset128" if unsigned else "s8",
    )
    if local:
        props["omit_unused_query"] = str(int(trim))
    onnx.helper.set_model_props(model, props)
    onnx.checker.check_model(model)
    return model


def export(source: Path, output: Path, *, unsigned=True, trim=True):
    if output.exists() or output.is_symlink():
        raise FileExistsError("choose a fresh output path")
    if source.is_symlink() or not source.is_file():
        raise ValueError("expected an exported ONNX file")
    model = onnx.load(source, load_external_data=False)
    convert(model, unsigned=unsigned, trim=trim)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects even a different file created while the
    # conversion was running. Never replace an input or another export.
    dest = output.open("xb")
    try:
        with dest:
            onnx.save_model(model, dest)
        with output.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    except BaseException:
        output.unlink(missing_ok=True)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--signed",
        action="store_true",
        help="keep INT8 for comparison on non-saturating processors",
    )
    p.add_argument(
        "--keep-query",
        action="store_true",
        help="retain the unused Local query for ablation",
    )
    args = p.parse_args()
    print(
        export(
            args.source, args.output, unsigned=not args.signed, trim=not args.keep_query
        )
    )


if __name__ == "__main__":
    main()
