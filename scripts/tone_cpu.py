"""Offline CPU experiment for the pinned Apache 2.0 T-One model.
Modifies only constant-weight MatMuls. Original files are never overwritten.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np

SOURCE = "707e4a282d5036304a0b8603ad83945840c3075f53c49911ef88c19bcc5a7d52"


def packed(weight, bits):
    if bits not in (7, 8):
        raise ValueError("7 or 8 bits")
    if weight.ndim != 2 or not np.isfinite(weight).all():
        raise ValueError("invalid weights")
    bound = 2 ** (bits - 1) - 1
    w = weight.astype(np.float32)
    scale = np.maximum(np.max(abs(w), axis=0, keepdims=False), 1e-7) / bound
    quant = np.rint(w / scale).clip(-bound, bound).astype(np.int8)
    return quant, scale


def main(src, dest, bits):
    import onnx
    from onnx import TensorProto as T
    from onnx import helper as H
    from onnx import numpy_helper as N

    if dest.exists() or dest.suffix != ".onnx":
        raise FileExistsError(dest)
    raw = src.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("unexpected T-One model")
    model = onnx.load_model_from_string(raw)
    del raw
    g = model.graph
    weights = {w.name: w for w in g.initializer}
    uses = collections.Counter(i for op in g.node for i in op.input)
    updated = []
    added = []
    removed = set()
    casted = {}
    for i, n in enumerate(g.node):
        if n.op_type != "MatMul" or n.domain or n.input[1] not in weights:
            updated.append(n)
            continue
        a, b = n.input
        weight = weights[b]
        if uses[b] != 1 or weight.data_type != T.FLOAT16 or len(weight.dims) != 2:
            updated.append(n)
            continue
        x, s = packed(N.to_array(weight), bits)
        prefix = f"shiro_cpu_{i}"
        q = prefix + "_q"
        k = prefix + "_scale"
        added.extend([N.from_array(x, q), N.from_array(s, k)])
        removed.add(b)
        if a not in casted:
            casted[a] = prefix + "_input"
            updated.append(H.make_node("Cast", [a], [casted[a]], to=T.FLOAT))
        p = prefix + "_output"
        updated.append(
            H.make_node(
                "DynamicQuantizeMatMul",
                [casted[a], q, k],
                [p],
                name=prefix,
                domain="com.microsoft",
            )
        )
        updated.append(H.make_node("Cast", [p], list(n.output), to=T.FLOAT16))
    assert len(removed) == 137 and all(
        t.domain != "com.microsoft" for t in model.opset_import
    )
    keep = [w for w in g.initializer if w.name not in removed]
    del g.initializer[:]
    del g.node[:]
    g.initializer.extend(keep + added)
    g.node.extend(updated)
    model.opset_import.append(H.make_opsetid("com.microsoft", 1))
    model.doc_string = f"T-Tech T-One, Apache-2.0. Shiro CPU experiment. {bits}-bit symmetric dynamic MatMul, floating output. Upstream SHA256 {SOURCE}"
    onnx.checker.check_model(model)
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = model.SerializeToString()
    with dest.open("xb") as f:
        f.write(data)
    print(
        json.dumps(
            {
                "n": len(removed),
                "casts": len(casted),
                "bits": bits,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--source", type=Path, default=Path(".local/models/tone.onnx"))
    p.add_argument("--bits", type=int, choices=(7, 8), default=7)
    args = p.parse_args()
    main(args.source, args.output, args.bits)
