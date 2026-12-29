"""Adapt the compact screen reader to rendered captions on a single CPU.

Uses the committed folded ONNX tensors as the initial network so the original
training directory, browser and frame recordings are not required.
"""

from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import itertools
import json
import re
import string
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from onnx import numpy_helper
from PIL import Image, ImageDraw, ImageFont
from torch import nn

from bench.quick_ocr import dynamic
from scripts.get_data import CORPORA
from shira.optim import optimizer
from shira.printnet import ALPHABET
from shira.quick_ocr import prepare
from shira.train_print import SmallReader
from shira.window_units import EXTRA, SYMBOLS, decode, session

ROOT = Path("/usr/share/fonts/truetype")
FONTS = (
    "liberation/LiberationSerif-Regular.ttf",
    "liberation/LiberationSerif-Regular.ttf",
    "liberation/LiberationSans-Regular.ttf",
    "liberation/LiberationSans-Regular.ttf",
    "liberation/LiberationMono-Regular.ttf",
    "liberation/LiberationSerif-Bold.ttf",
    "liberation/LiberationSans-Bold.ttf",
    "dejavu/DejaVuSans.ttf",
    "dejavu/DejaVuSerif.ttf",
    "dejavu/DejaVuSans-Bold.ttf",
    "open-sans/OpenSans-Regular.ttf",
    "open-sans/OpenSans-Bold.ttf",
)
QA = Path("data/raw/qa.jsonl")
SOURCE = Path("models/glyph_check.onnx")
WEIGHTS = "1be97afb267531b258070ab6f4b59a92f81069fdf99c5be7b28dc9c1625728f8"
ENGLISH = """
action address agent amount article account archive attention available
background batch beginning billing browser calendar cancel centre change check
click close column comment compare confirm connected continue copy count
create current custom dark data date default delete details device document
domain download edit email enable end entry export favourite field file filter
finish folder font format forward from group header help hide image import
include information insert item key label language layout left level letter
limit line list local location mail manage message model mode more name need
network next note number office online open options order output page panel
password path payment phone picture platform position previous print process
product profile project properties quantity quick recent refresh region
release remove rename repeat replace report request reset result return right
row run save screen search select send service settings sheet show size source
start state status stop style support system table test text time title tool
total type update use value version view volume window word work yes
"""


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def words():
    if digest(QA) != CORPORA["qa"][-1]:
        raise ValueError("unexpected public QA snapshot")
    counts = collections.Counter()
    with QA.open(encoding="utf8") as stream:
        for line in itertools.islice(stream, 15000):
            counts.update(
                s.lower()
                for s in re.findall(r"[а-яА-ЯёЁ]{3,14}", json.loads(line)["question"])
            )
    return sorted(word for word, n in counts.items() if n >= 3)


def replace_bn(module):
    # In an exported ONNX the batch-normalization affine terms already
    # belong to the corresponding convolution weights and bias.
    for key, block in module.named_children():
        if isinstance(block, nn.BatchNorm2d):
            setattr(module, key, nn.Identity())
        else:
            replace_bn(block)


def layers(net, model):
    ops = [x for x in net.modules() if isinstance(x, nn.Conv2d)]
    keys = [node.input[1:3] for node in model.graph.node if node.op_type == "Conv"]
    return zip(ops, keys, strict=True)


def load_net(model):
    net = SmallReader()
    replace_bn(net)
    initial = {v.name: numpy_helper.to_array(v) for v in model.graph.initializer}
    for op, (weight, bias) in layers(net, model):
        op.weight = nn.Parameter(torch.from_numpy(initial[weight].copy()))
        op.bias = nn.Parameter(torch.from_numpy(initial[bias].copy()))
    return net.to(memory_format=torch.channels_last)


def extend(net):
    # Start each unfamiliar symbol near a visually similar old class,
    # preserving the original 70 logits exactly. CTC blank stays at 0.
    index = [1 + ALPHABET.index(s) for s in "pse8iiil1n"]
    if len(index) != len(EXTRA):
        raise ValueError("incompatible caption alphabet")
    head = net.net[-1]
    weight = head.weight.detach()
    bias = head.bias.detach()
    head.weight = nn.Parameter(torch.cat((weight, weight[index] * 0.62)))
    head.bias = nn.Parameter(torch.cat((bias, bias[index] - 2.0)))
    head.out_channels = len(SYMBOLS) + 1


def serialize(net, model):
    model.graph.output[0].type.tensor_type.shape.dim[2].dim_value = len(SYMBOLS) + 1
    targets = {v.name: v for v in model.graph.initializer}
    for op, ids in layers(net, model):
        for parameter, name in zip((op.weight, op.bias), ids, strict=True):
            targets[name].CopyFrom(
                numpy_helper.from_array(parameter.detach().numpy(), name)
            )
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "converted.onnx"
        onnx.save(model, path)
        return dynamic(path)


@functools.lru_cache(maxsize=512)
def glyphs(font, size):
    return ImageFont.truetype(str(ROOT / font), size)


class Batches:
    def __init__(self, ru, valid, seed):
        self.rng = np.random.default_rng(seed)
        self.ru, self.en = (
            [s for i, s in enumerate(words) if (i % 9 == 0) == valid]
            for words in (ru, ENGLISH.split())
        )
        self.canvas = Image.new("L", (560, 68))
        self.draw = ImageDraw.Draw(self.canvas)

    def choose(self, seq):
        return seq[int(self.rng.integers(len(seq)))]

    def phrase(self):
        r = self.rng.random()
        if r < 0.35:
            phrase = self.choose(self.ru)
        elif r < 0.46:
            phrase = self.choose(self.en)
        elif r < 0.56:
            seq = self.choose((self.ru, self.ru, self.en))
            phrase = self.choose(seq)[:6] + " " + self.choose(seq)[:7]
        elif r < 0.72:
            word = self.choose(self.ru)[:8]
            unit = self.choose("₽₽$€%")
            phrase = self.choose(
                (
                    f"{word}, {unit}",
                    f"{word} {unit}",
                    f"{int(self.rng.integers(1, 5000))},{int(self.rng.integers(100)):02d} {unit}",
                )
            )
        elif r < 0.84:
            a, b, c = self.rng.integers(0, 999, 3)
            phrase = self.choose(
                (
                    f"{a} {b:03d},{c % 100:02d}",
                    f"{a}.{b:03d}",
                    f"{b}-{c}",
                    f"{a:03d}/{b:03d}",
                    f"№ {c}",
                    f"{a % 24:02d}:{b % 60:02d}",
                )
            )
        elif r < 0.89:
            phrase = (
                self.choose(self.ru)[:5]
                + f" {int(self.rng.integers(1, 1000)):03d}-"
                + self.choose("абвгжрц")
            )
        else:
            letters = self.choose(
                (
                    ALPHABET[26:58],
                    ALPHABET[26:58],
                    string.ascii_lowercase,
                    string.digits,
                )
            )
            size = int(self.rng.integers(2, 10))
            phrase = "".join(self.choose(letters) for _ in range(size))
        case = self.rng.random()
        return (
            phrase.upper()
            if case < 0.05
            else phrase.capitalize()
            if case < 0.88
            else phrase
        )

    def image(self, phrase):
        rng = self.rng
        face = self.choose(FONTS)
        if "₽" in phrase:
            face = self.choose(
                (
                    "dejavu/DejaVuSans.ttf",
                    "dejavu/DejaVuSerif.ttf",
                    "dejavu/DejaVuSans-Bold.ttf",
                )
            )
        size = int(rng.integers(12, 34))
        font = glyphs(face, size)
        self.canvas.paste(0, (0, 0, *self.canvas.size))
        self.draw.text((10, 46), phrase, font=font, anchor="ls", fill=255)
        left, top, right, bottom = self.canvas.getbbox()
        img = np.asarray(self.canvas.crop((left - 3, top - 3, right + 3, bottom + 3)))
        if rng.random() < 0.46:
            img = cv2.resize(
                img, None, fx=rng.uniform(0.68, 1.10), fy=rng.uniform(0.70, 1.08)
            )
        if rng.random() < 0.4:
            img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.37, 0.80))
        img = np.uint8((img.astype(np.float32) / 255) ** rng.uniform(0.76, 1.34) * 255)
        photo = rng.random() < 0.24
        if photo:
            img = np.clip(
                img.astype(np.float32) + rng.normal(0, 3.5, img.shape), 0, 255
            ).astype(np.uint8)
        prepared = prepare(img, (0, 0, img.shape[1], img.shape[0]), 22, 170)
        return prepared

    def batch(self, count):
        x = np.zeros((count, 1, 32, 192), np.float32)
        target = np.zeros((count, 18), np.int64)
        lengths = []
        text = []
        for i in range(count):
            # A tiny sequence of purely vertical strokes can disappear
            # during augmentation. Draw a fresh crop instead of labeling noise.
            for _ in range(8):
                s = self.phrase()
                patch = self.image(s)
                if patch is not None:
                    break
            else:
                raise RuntimeError("failed to render any caption")
            h, w = patch.shape
            y = (32 - h) // 2 + int(self.rng.integers(-1, 2))
            left = int(self.rng.integers(4, 7))
            x[i, 0, y : y + h, left : left + w] = patch / 255
            ids = [1 + SYMBOLS.index(c) for c in s.casefold().replace("ё", "е")]
            text.append("".join(SYMBOLS[k - 1] for k in ids))
            target[i, : len(ids)] = ids
            lengths.append(len(ids))
        return (
            torch.from_numpy(x),
            torch.from_numpy(target),
            torch.tensor(lengths),
            text,
        )


@torch.inference_mode()
def exact(net, valid):
    n = right = 0
    for x, _, _, texts in valid:
        output = decode(net(x).numpy())
        for text, (read, _) in zip(texts, output, strict=True):
            n += 1
            right += int(text == read)
    return [right, n]


@torch.inference_mode()
def parity(net, data, x):
    engine = session(data)
    a = net(x).numpy()
    b = engine.run(None, {"ink": x.numpy()})[0]
    error = float(np.max(np.abs(a - b)))
    if error > 1e-3 or not np.isfinite(error):
        raise ValueError(f"incorrect ONNX transfer ({error})")
    return error


def train(output, report, *, seed=517093, steps=2400, batch=32, lr=0.0001):
    start = time.monotonic()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    if digest(SOURCE) != WEIGHTS:
        raise ValueError("expected the folded display checkpoint")
    model = onnx.load(SOURCE)
    net = load_net(model)
    terms = words()
    dev = Batches(terms, True, seed + 1)
    batches = Batches(terms, False, seed)
    valid = [dev.batch(32) for _ in range(24)]
    reference = valid[0][0][:6]
    initial_error = parity(net, SOURCE, reference)
    extend(net)
    log = {
        "extra": EXTRA,
        "head_lr": 0.003,
        "width": 192,
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "lr": lr,
        "optimizer": "ShiraStep",
        "qa_sha256": CORPORA["qa"][-1],
        "words": len(terms),
        "fonts": {f: digest(ROOT / f) for f in FONTS},
        "initial_sha256": WEIGHTS,
        "parameters": sum(p.numel() for p in net.parameters()),
        "transfer_error": initial_error,
        "validation": [],
    }
    print(
        "loaded", log["parameters"], "initial error", log["transfer_error"], flush=True
    )
    head = list(net.net[-1].parameters())
    body = list(net.parameters())[: -len(head)]
    opt = optimizer(
        "shira", [{"params": body}, {"params": head, "lr": log["head_lr"]}], lr
    )
    loss = nn.CTCLoss(blank=0, zero_infinity=True)
    full = torch.full((batch,), 48, dtype=torch.long)
    best = -1
    for step in range(steps + 1):
        if step:
            x, y, length, _ = batches.batch(batch)
            z = net(x)
            error = loss(z.log_softmax(-1).transpose(0, 1), y, full, length)
            opt.zero_grad(set_to_none=True)
            error.backward()
            opt.step()
        if step in (0, 10, 25, 50, steps) or step % 100 == 0:
            value, n = exact(net, valid)
            heartbeat = {"step": step, "right": value, "n": n}
            if step:
                heartbeat["batch_loss"] = round(float(error.detach()), 6)
            log["validation"].append(heartbeat)
            print(heartbeat, "seconds", round(time.monotonic() - start, 1), flush=True)
            if value > best:
                best = value
                data = serialize(net, model)
                log["best_step"] = step
                log["max_export_error"] = max(
                    parity(net, data, reference[:, :, :, :width])
                    for width in (80, 144, 192)
                )
                output.write_bytes(data)
                log["sha256"] = digest(output)
            report.write_text(json.dumps(log, indent=2) + "\n", encoding="utf8")
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0001)
    a = parser.parse_args()
    train(a.out, a.report, steps=a.steps, batch=a.batch, lr=a.lr)
