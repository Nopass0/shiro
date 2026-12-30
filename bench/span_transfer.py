"""Warm-start the reader from a published small QA encoder. No corpus from it is used.

Initialize an optional input adapter by ridge regression on the *shared token
vocabulary only*. No validation document is involved in estimating the map.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from bench.span_data import parts
from bench.span_train import D, Inputs, SpanNet, measure

REPO = "Den4ikAI/rubert-tiny-squad"
REVISION = "b6d676af5c3b425f05068396e9778bf89d059835"
PINS = {
    "pytorch_model.bin": "9821367ea0c6390252cdd0a4035d5d23f9063975b85ef189ba2738d0ff25d562",
    "vocab.txt": "f056a69b097422652053bf87565c35543e5d81540ca4b7dddd28de4157a969e0",
}


def load(path, tok, online):
    for name, digest in PINS.items():
        p = path / name
        if online:
            from scripts.get_vision import download

            download(
                f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", p, digest
            )
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"incorrect source {name}")
    v = (path / "vocab.txt").read_text(encoding="utf8").splitlines()
    if len(v) != tok.get_vocab_size() or any(
        tok.id_to_token(i) != t for i, t in enumerate(v)
    ):
        raise ValueError("non-identical vocabularies")
    state = torch.load(
        path / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    return {k[5:]: v for k, v in state.items() if k.startswith("bert.")}, {
        k.removeprefix("qa_outputs."): v
        for k, v in state.items()
        if k.startswith("qa_outputs.")
    }


def align(x, y, ridge=1.0):
    """penalty ridge * ||M - I||^2 with an unpenalized intercept."""
    if x.ndim != 2 or x.shape != y.shape or x.shape[0] < 2 or ridge <= 0:
        raise ValueError("alignment inputs")
    mx, my = x.mean(0), y.mean(0)
    a, b = x - mx, y - my
    # solve (A'A + λI)(M-I) = A'(B-A)
    ident = torch.eye(a.shape[1], dtype=x.dtype, device=x.device)
    mat = ident + torch.linalg.solve(a.T @ a + ridge * ident, a.T @ (b - a))
    return mat, my - mx @ mat


def prepare(args):
    torch.set_num_threads(1)
    torch.manual_seed(719)
    inputs = Inputs(args.base)
    original, head = load(args.source, inputs.tok, args.online)
    x = torch.from_numpy(inputs.table.astype(np.float32) * inputs.scale)
    y = original.pop("embeddings.word_embeddings.weight").float()
    if x.shape != y.shape or x.shape[1] != D:
        raise ValueError("different token embeddings")
    mapping, bias = align(x, y)

    def error(pred, target):
        return round(
            float(
                torch.linalg.vector_norm(pred - target)
                / torch.linalg.vector_norm(target)
            ),
            6,
        )

    report = {
        "source": REPO,
        "revision": REVISION,
        "tokens": len(x),
        "direct_error": error(x, y),
        "affine_error": error(x @ mapping + bias, y),
    }
    del x, y
    print(report, flush=True)
    _, dev = parts(args.raw, args.online)
    args.out.mkdir(exist_ok=True, parents=True)
    for mode in ("direct", "affine"):
        net = SpanNet(args.src, adapter=mode == "affine", weights=original)
        net.head.load_state_dict(head)
        if mode == "affine":
            with torch.no_grad():
                net.adapter.weight.copy_(mapping.T)
                net.adapter.bias.copy_(bias)
        save_file(net.state_dict(), str(args.out / (mode + ".safetensors")))
        report[mode] = measure(net, inputs, dev)
        print(mode, report[mode], flush=True)
    (args.out / "start.json").write_text(json.dumps(report, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=Path("data/raw/reader-qa"))
    p.add_argument("--online", action="store_true")
    p.add_argument("--raw", type=Path, default=Path("data/raw/tydi"))
    p.add_argument("--src", type=Path, default=Path("data/raw/semantic"))
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    prepare(p.parse_args())
