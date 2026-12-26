"""Train a compact CPU reader on public examples and synthetic contrasts.

Only training imports PyTorch. The reader reuses the project's table of
quantized Russian word embeddings, never a second copy of its vocabulary.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from bench.work_meaning import LABELS, MODEL, checksum
from shira.semantic import Meaning

SOURCE = Path("data/raw/semantic/model.safetensors")
SOURCE_SHA = "92ef89061050e29f478b5037430789109fece437a938fe1c4ab686828441d107"
STAGES = tuple(dict.fromkeys(label.split(".")[0] for label in LABELS))
NUM_LABELS = len(LABELS) + 1
NUM_STAGES = len(STAGES) + 1
GROUPS = np.asarray(
    [STAGES.index(label.split(".")[0]) for label in LABELS] + [len(STAGES)]
)
HIDDEN = 312
HEADS = 12
WIDTH = 26


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(HIDDEN, 3 * HIDDEN)
        self.out = nn.Linear(HIDDEN, HIDDEN)
        self.norm1 = nn.LayerNorm(HIDDEN, eps=1e-12)
        self.up = nn.Linear(HIDDEN, 600)
        self.down = nn.Linear(600, HIDDEN)
        self.norm2 = nn.LayerNorm(HIDDEN, eps=1e-12)

    @torch.no_grad()
    def load(self, src, i):
        prefix = f"encoder.layer.{i}."
        for name, layer in (
            ("attention.output.dense", self.out),
            ("attention.output.LayerNorm", self.norm1),
            ("intermediate.dense", self.up),
            ("output.dense", self.down),
            ("output.LayerNorm", self.norm2),
        ):
            for part in ("weight", "bias"):
                getattr(layer, part).copy_(src.get_tensor(prefix + name + "." + part))
        for part in ("weight", "bias"):
            values = [
                src.get_tensor(prefix + f"attention.self.{q}." + part)
                for q in ("query", "key", "value")
            ]
            getattr(self.qkv, part).copy_(torch.cat(values))

    def forward(self, x, bias):
        n, l = x.shape[:2]
        q, k, v = (
            self.qkv(x).reshape(n, l, 3, HEADS, WIDTH).permute(2, 0, 3, 1, 4).unbind(0)
        )
        if torch.onnx.is_in_onnx_export():
            att = F.softmax(q @ k.transpose(-2, -1) * (WIDTH**-0.5) + bias, dim=-1) @ v
        else:
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0)
        x = self.norm1(x + self.out(att.transpose(1, 2).reshape(n, l, HIDDEN)))
        return self.norm2(x + self.down(F.gelu(self.up(x))))


class Context(nn.Module):
    """Load only the small encoder layers without mapping the unused FP32 lexicon."""

    def __init__(self, source=SOURCE):
        super().__init__()
        if checksum(source) != SOURCE_SHA:
            raise ValueError("Unexpected local RuBERT checkpoint.")
        self.norm = nn.LayerNorm(HIDDEN, eps=1e-12)
        self.layers = nn.ModuleList([Layer() for _ in range(3)])
        with safe_open(source, framework="pt", device="cpu") as src, torch.no_grad():
            pos = src.get_tensor("embeddings.position_embeddings.weight")[:96]
            types = src.get_tensor("embeddings.token_type_embeddings.weight")[:1]
            self.register_buffer("pos", pos + types)
            self.norm.weight.copy_(src.get_tensor("embeddings.LayerNorm.weight"))
            self.norm.bias.copy_(src.get_tensor("embeddings.LayerNorm.bias"))
            for i, block in enumerate(self.layers):
                block.load(src, i)

    def forward(self, x, mask, first=0, last=3):
        if first == 0:
            x = self.norm(x + self.pos[None, : x.shape[1]])
        bias = (mask[:, None, None, :] - 1.0) * 10000.0
        for layer in self.layers[first:last]:
            x = layer(x, bias)
        return x


class LocalTokens(nn.Module):
    """A small contextual head directly over the fixed token table."""

    def __init__(self, width=128):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, width))
        self.left = nn.Conv1d(width, width, kernel_size=3, padding=1)
        self.right = nn.Conv1d(width, width, kernel_size=5, padding=2)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, mask):
        mask = mask[:, :, None]
        z = self.projection(x) * mask
        seq = z.transpose(1, 2)
        features = self.left(seq) + self.right(seq)
        return self.norm(z + F.gelu(features).transpose(1, 2)) * mask


class Reader(nn.Module):
    """Joint operation relevance and within-operation polarity."""

    def __init__(self, depth=1, drop=0.12):
        super().__init__()
        self.depth = depth
        dim = HIDDEN if depth >= 0 else 128
        if depth >= 0:
            self.base = Context().requires_grad_(False)
            for i in range(depth):
                self.base.layers[-1 - i].requires_grad_(True)
        else:
            self.base = LocalTokens(dim)
        self.head = nn.Sequential(
            nn.LayerNorm(3 * dim),
            nn.Dropout(drop),
            nn.Linear(3 * dim, 192),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(192, NUM_LABELS + NUM_STAGES),
        )
        self.cached = False

    def forward(self, x, mask):
        if self.depth < 0 or not self.cached:
            x = self.base(x, mask)
        elif self.depth:
            x = self.base(x, mask, first=3 - self.depth)
        avg = (x * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1.0)
        peak = (x + (mask[:, :, None] - 1.0) * 100.0).amax(1)
        return self.head(torch.cat((x[:, 0], avg, peak), dim=1))


def batch_embeddings(model, ids):
    return torch.from_numpy(model.table[ids].astype(np.float32) * model.scale[ids])


def validate_context(model, net):
    inputs = model.tokenize(
        ["Мне нужен полный список.", "Выбери самую раннюю дату.", "Проверь числа."]
    )
    x = batch_embeddings(model, inputs)
    with torch.no_grad():
        actual = F.normalize(
            net(x, torch.from_numpy((inputs != 0).astype("f4")))[:, 0], dim=1
        )
    ref = model.embed(inputs)
    value = float((actual.numpy() * ref).sum(1).min())
    if value < 0.9999:
        raise ValueError("Unexpected difference from the local semantic encoder.")
    return value


def clean(s):
    return " ".join(s.lower().replace("ё", "е").split()).strip(".! ?")


def data(free=True):
    """(sentence, class, source). No downstream development text enters fitting."""
    from bench.deskwork.language import PHRASES
    from bench.work_meaning import observed_templates

    rows = []
    for stage, choices in PHRASES.items():
        for value, texts in choices.items():
            for text in texts:
                rows.append(
                    (clean(text), LABELS.index(stage + "." + value), "dictionary")
                )
    known, seen = observed_templates(180)
    for line in sorted(seen):
        choices = known.get(line, ())
        if len(choices) <= 1:
            index = LABELS.index(choices[0]) if choices else len(LABELS)
            rows.append((clean(line), index, "brief"))
    if free:
        from bench.deskwork.transfer import examples

        for label, text, kind in examples():
            index = LABELS.index(label) if label else len(LABELS)
            rows.append((clean(text), index, kind))
    result = {}
    for text, label, source in rows:
        if not text:
            raise ValueError("Empty example")
        if text in result and result[text][0] != label:
            raise ValueError("Ambiguous training utterance", text)
        result[text] = (label, source)
    return [(text, *values) for text, values in result.items()]


class Batches:
    """Bucket by token count. Only constant lower layers are cached in host RAM."""

    def __init__(self, model, net, rows):
        self.model = model
        self.ids = model.tokenize([s for s, _, _ in rows])
        self.y = torch.tensor([n for _, n, _ in rows], dtype=torch.long)
        self.length = (self.ids != 0).sum(1)
        self.cached = None
        if 0 <= net.depth < 3:
            self.cached = []
            net.eval()
            with torch.no_grad():
                for start in range(0, len(rows), 24):
                    idx = np.arange(start, min(start + 24, len(rows)))
                    x, m, _ = self.batch(idx, uncached=True)
                    value = net.base(x, m, last=3 - net.depth)
                    self.cached.extend(
                        [
                            v[:n].clone()
                            for v, n in zip(value, self.length[idx], strict=True)
                        ]
                    )
            net.cached = True

    def batch(self, idx, uncached=False):
        l = int(self.length[idx].max())
        ids = self.ids[idx, :l]
        mask = torch.from_numpy((ids != 0).astype("f4"))
        if uncached or self.cached is None:
            x = batch_embeddings(self.model, ids)
        else:
            x = nn.utils.rnn.pad_sequence(
                [self.cached[i] for i in idx], batch_first=True
            )
        return x, mask, self.y[idx]

    def schedule(self, rng, size):
        idx = np.argsort(self.length + rng.normal(0, 2, len(self.y)))
        blocks = [idx[i : i + size] for i in range(0, len(idx), size)]
        rng.shuffle(blocks)
        return blocks


def loss_for(output, y):
    stage = torch.from_numpy(GROUPS)[y]
    return F.cross_entropy(
        output[:, :NUM_LABELS], y, label_smoothing=0.015
    ) + 0.4 * F.cross_entropy(output[:, NUM_LABELS:], stage, label_smoothing=0.02)


@torch.no_grad()
def predict(net, model, lines, size=32):
    if not lines:
        return np.zeros((0, NUM_LABELS + NUM_STAGES), "f4")
    net.eval()
    state = net.cached
    net.cached = False
    values = []
    try:
        for i in range(0, len(lines), size):
            ids = model.tokenize(lines[i : i + size])
            values.append(
                net(
                    batch_embeddings(model, ids),
                    torch.from_numpy((ids != 0).astype("f4")),
                ).numpy()
            )
    finally:
        net.cached = state
    return np.vstack(values)


def train_model(
    model, depth=1, epochs=8, size=24, seed=131, extra=True, rows=None, rate=None
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Reader(depth)
    rows = data(extra) if rows is None else rows
    start = time.process_time()
    batches = Batches(model, net, rows)
    slots = [{"params": net.head.parameters(), "lr": 0.002}]
    if depth:
        slots.append(
            {
                "params": [p for p in net.base.parameters() if p.requires_grad],
                "lr": rate or (0.00014 if depth > 0 else 0.0018),
            }
        )
    opt = torch.optim.AdamW(slots, weight_decay=0.012)
    total = math.ceil(len(rows) / size) * epochs
    warm = max(3, total // 12)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda step: min(
            (step + 1) / warm, 0.1 + 0.9 * max(0, total - step) / (total - warm)
        ),
    )
    profile = {
        "examples": len(rows),
        "depth": depth,
        "seed": seed,
        "epochs": epochs,
        "size": size,
        "parameters": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "token_length": float(batches.length.mean()),
        "setup_seconds": round(time.process_time() - start, 3),
    }
    print(profile, flush=True)
    for epoch in range(epochs):
        correct = 0
        total_loss = 0
        net.train()
        for idx in batches.schedule(rng, size):
            x, m, y = batches.batch(idx)
            out = net(x, m)
            loss = loss_for(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            scheduler.step()
            total_loss += float(loss.detach()) * len(idx)
            correct += int((out.detach()[:, :NUM_LABELS].argmax(1) == y).sum())
        print(
            f"{epoch + 1}/{epochs} cpu={time.process_time() - start:.2f} loss={total_loss / len(rows):.4f} fit={correct / len(rows):.4f}",
            flush=True,
        )
    net.cached = False
    net.eval()
    profile.update(
        cpu_seconds=round(time.process_time() - start, 3),
        final_fit=round(correct / len(rows), 6),
    )
    return net, profile


NOTICE = """RuBERT Tiny Turbo by sergeyzh, based on RuBERT Tiny2 by cointegrated.
MIT license as stated by the two model cards (no separate license file or year).
https://huggingface.co/sergeyzh/rubert-tiny-turbo/tree/93769a3baad2b037e5c2e4312fccf6bcfe082bf1
https://huggingface.co/cointegrated/rubert-tiny2/tree/e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae
Shiro adapted the contextual encoder on synthetic Russian office instructions,
added prediction heads, and exported to ONNX. The fixed word table is shared.

MIT License
Attribution: sergeyzh (RuBERT Tiny Turbo) and cointegrated (RuBERT Tiny2).

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""


def _half_storage(graph):
    """Store large constant matrices in fp16; keep all CPU operations in fp32."""
    from onnx import TensorProto, helper, numpy_helper

    before = []
    for value in graph.initializer:
        if value.data_type != TensorProto.FLOAT or math.prod(value.dims) < 1024:
            continue
        name = value.name
        w = numpy_helper.to_array(value).astype(np.float16)
        value.CopyFrom(numpy_helper.from_array(w, name + "_half"))
        before.append(
            helper.make_node("Cast", [value.name], [name], to=TensorProto.FLOAT)
        )
    current = list(graph.node)
    del graph.node[:]
    graph.node.extend(before + current)


def export(model, net, dest, *, half=True):
    import io

    import onnx

    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    net.cached = False
    net.eval()
    blob = io.BytesIO()
    ids = model.tokenize(
        ["Выберите дату конвертации.", "Подойдёт исходная запись по номеру."]
    )
    x = batch_embeddings(model, ids)
    mask = torch.from_numpy((ids != 0).astype("f4"))
    with torch.no_grad():
        torch.onnx.export(
            net,
            (x, mask),
            blob,
            input_names=["x", "mask"],
            output_names=["scores"],
            dynamic_axes={
                "x": {0: "rows", 1: "tokens"},
                "mask": {0: "rows", 1: "tokens"},
                "scores": {0: "rows"},
            },
            opset_version=17,
            dynamo=False,
        )
    proto = onnx.load_model_from_string(blob.getvalue())
    if half:
        _half_storage(proto.graph)
    meta = {
        "shiro_reader": "1",
        "rubert_sha256": SOURCE_SHA,
        "legal": NOTICE,
        "classes": json.dumps(LABELS),
        "topics": json.dumps(STAGES),
        "depth": str(net.depth),
        "storage": "fp16" if half else "fp32",
    }
    onnx.helper.set_model_props(proto, meta)
    onnx.checker.check_model(proto)
    with dest.open("xb") as file:
        file.write(proto.SerializeToString())


def compare(model, net, dest, rows):
    from shira.ocr import session

    deployed = session(dest, threads=1)
    ts = []
    diffs = []
    matching = 0
    for i in range(0, len(rows), 16):
        lines = [s for s, _, _ in rows[i : i + 16]]
        ids = model.tokenize(lines)
        inputs = {
            "x": batch_embeddings(model, ids).numpy(),
            "mask": (ids != 0).astype("f4"),
        }
        reference = predict(net, model, lines)
        t = time.process_time()
        result = deployed.run(None, inputs)[0]
        ts.append((time.process_time() - t) * 1000)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite reader logits")
        diffs.append(np.abs(reference - result))
        matching += int(
            (
                reference[:, :NUM_LABELS].argmax(1) == result[:, :NUM_LABELS].argmax(1)
            ).sum()
        )
    diffs = np.vstack(diffs)
    return {
        "sha256": checksum(dest),
        "bytes": dest.stat().st_size,
        "max_abs_error": float(diffs.max()),
        "mean_abs_error": float(diffs.mean()),
        "top1_agreement": matching,
        "rows": len(rows),
        "reader_cpu_ms_per_16": round(float(np.median(ts)), 3),
    }


def corpus(variant):
    if variant == "dictionary":
        return data(False)
    exclude = {
        "free": {"contrast", "numbers", "background", "passage"},
        "natural": {"contrast", "numbers"},
        "mixed": set(),
    }[variant]
    return [line for line in data() if line[2] not in exclude]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--output", type=Path, required=True, help="fresh ONNX destination")
    p.add_argument("--report", type=Path)
    p.add_argument("--depth", type=int, choices=(-1, 0, 1, 3), default=3)
    p.add_argument(
        "--corpus",
        choices=("natural", "mixed", "free", "dictionary"),
        default="natural",
    )
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--fp32", action="store_true")
    a = p.parse_args()
    if a.epochs < 1 or a.epochs > 50:
        p.error("invalid epoch count")
    if a.report and a.report.resolve() == a.output.resolve():
        p.error("output paths must be distinct")
    for file in (a.output, a.report):
        if file and (file.exists() or file.is_symlink()):
            p.error("choose a new output file")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = Meaning(a.model, threads=1)
    similarity = validate_context(model, Context())
    rows = corpus(a.corpus)
    net, profile = train_model(model, a.depth, epochs=a.epochs, rows=rows)
    export(model, net, a.output, half=not a.fp32)
    stats = {
        "training": profile,
        "corpus": a.corpus,
        "fp16_storage": not a.fp32,
        "reference_cosine": similarity,
        "source_sha256": SOURCE_SHA,
        "deployment": compare(model, net, a.output, rows),
    }
    text = json.dumps(stats, indent=2, allow_nan=False)
    if a.report:
        with a.report.open("x", encoding="utf8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
