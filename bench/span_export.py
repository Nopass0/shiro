"""Export the small Russian span head without duplicating the client's word table."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper as oh
from onnx import numpy_helper as nph
from safetensors.torch import load_file

from bench.span_train import D, SpanNet
from scripts.tone_cpu import packed
from shira.ocr import session
from shira.span_reader import MODEL, WINDOW

FIELDS = ["x", "segment", "mask"]


def compress(src, dest, expected=12):
    model = onnx.load(src)
    graph = model.graph
    found = {w.name: w for w in graph.initializer}
    used = set()
    new = []
    for op in graph.node:
        if op.op_type != "MatMul" or op.input[1] not in found:
            new.append(op)
            continue
        a, b = op.input
        w = nph.to_array(found[b])
        if w.shape[-1] == 2:  # preserve the final two logit projections
            new.append(op)
            continue
        assert w.ndim == 2 and w.dtype == np.float32
        assert b not in used
        used.add(b)
        weight, scale = packed(w, 7)
        q = "compact_" + str(len(used))
        graph.initializer.extend(
            [nph.from_array(weight, q), nph.from_array(scale, q + "_scale")]
        )
        new.append(
            oh.make_node(
                "DynamicQuantizeMatMul",
                [a, q, q + "_scale"],
                list(op.output),
                name=q + "_project",
                domain="com.microsoft",
            )
        )
    if len(used) != expected:
        raise ValueError(f"Expected {expected} constant projections, got {len(used)}")
    for key in used:
        graph.initializer.remove(found[key])
    del graph.node[:]
    graph.node.extend(new)
    model.opset_import.append(oh.make_opsetid("com.microsoft", 1))
    model.doc_string += " Quantized linear projections with channel scales in Shiro."
    onnx.checker.check_model(model)
    dest.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, dest)


def sample(n, t, rng):
    x = rng.normal(0.0, 0.03, size=(n, t, D)).astype(np.float32)
    seg = np.ones((n, t), np.int64)
    seg[:, : max(2, t // 4)] = 0
    mask = np.ones((n, t), np.float32)
    for i in range(n):
        seg[i, t - 1 - i :] = 0
        mask[i, t - i :] = 0
    return x, seg, mask


def torch_inputs(args):
    return tuple(torch.from_numpy(x) for x in args)


def describe(path):
    return {
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


@torch.inference_mode()
def export(checkpoint, out, weights):
    torch.set_num_threads(1)
    state = load_file(str(checkpoint))
    net = SpanNet(weights, adapter="adapter.weight" in state).eval()
    net.load_state_dict(state)
    rng = np.random.default_rng(3946)
    fp = out / "float" / MODEL
    fp.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        net,
        torch_inputs(sample(2, 33, rng)),
        str(fp),
        input_names=FIELDS,
        output_names=["logits"],
        dynamic_axes={k: {0: "batch", 1: "time"} for k in [*FIELDS, "logits"]},
        opset_version=17,
        dynamo=False,
    )
    m = onnx.load(fp)
    m.doc_string = (
        "Shiro Russian extractive QA. Adapted from Den4ikAI/rubert-tiny-squad with sergeyzh/rubert-tiny-turbo embeddings and TyDi QA GoldP. See SOURCES.md."
        if "adapter.weight" in state
        else "Shiro Russian extractive QA. Fine-tuned from sergeyzh/rubert-tiny-turbo, trained on TyDi QA GoldP. See SOURCES.md."
    )
    onnx.checker.check_model(m)
    onnx.save_model(m, fp)
    q7 = out / "q7" / MODEL
    compress(fp, q7, expected=12 + int("adapter.weight" in state))
    sessions = [session(p, 1) for p in (fp, q7)]
    checks = []
    for n, t in [(1, 5), (2, 23), (1, 128), (4, WINDOW)]:
        inputs = sample(n, t, rng)
        ref = net(*torch_inputs(inputs)).cpu().numpy()
        valid = inputs[1].astype(bool)
        valid[:, 0] = True
        errors = []
        for i, model in enumerate(sessions):
            logits = model.run(None, dict(zip(FIELDS, inputs, strict=True)))[0]
            if (
                logits.shape != ref.shape
                or not np.isfinite(logits).all()
                or not (logits[~valid] < -9500).all()
            ):
                raise AssertionError("malformed output")
            delta = np.abs(logits[valid] - ref[valid])
            if i == 0 and delta.max() > 0.001:
                raise ValueError("ONNX drift in the unquantized path")
            errors.append([float(delta.max()), float(delta.mean())])
        checks.append(
            {
                "batch": n,
                "time": t,
                "float_max_mean": errors[0],
                "q7_max_mean": errors[1],
            }
        )
    report = {
        "checkpoint": describe(checkpoint),
        "float": describe(fp),
        "q7": describe(q7),
        "checks": checks,
    }
    (out / "export.json").write_text(json.dumps(report, indent=2) + "\n", "utf8")
    print(report["float"], report["q7"], max(v["float_max_mean"][0] for v in checks))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--weights", type=Path, default=Path("data/raw/semantic"))
    args = p.parse_args()
    export(args.checkpoint, args.out, args.weights)
