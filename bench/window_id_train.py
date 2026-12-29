"""Adapt the single-crop display verifier on development-only document IDs.

Keep the primary detector, privacy reader, independent table reader and
full-line PP-OCR unchanged. Training uses only the existing allow-listed
Win32 development set plus independently drawn words and digit strings.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch

from bench.window_caption_train import (
    FONTS,
    ROOT,
    Batches,
    digest,
    exact,
    load_net,
    parity,
    words,
)
from bench.window_lens_train import export
from bench.window_table_train import crops
from scripts.get_data import CORPORA
from shira.optim import optimizer
from shira.printnet import ALPHABET, crop

SOURCE = Path("models/display.onnx")
SOURCE_ID = "af41e4f71101b968d1b62162c94b860309cb5749c11fd03c1f65dba550642472"
IDENTIFIER = re.compile(r"(?:[а-я]{2,16}|[a-z]{2,16}) [0-9]{3,9}")


def identifiers(items):
    return [
        (text, patch)
        for role, text, patch in items
        if role == "id" and IDENTIFIER.fullmatch(text)
    ]


class Batch(Batches):
    def __init__(self, vocab, rows, valid, seed):
        super().__init__(vocab, valid, seed)
        self.rows = rows
        self.valid = valid

    def phrase(self):
        name = self.choose(self.choose((self.en, self.ru)))[:8]
        s = self.rng.random()
        if s < 0.12:
            return name.capitalize()
        length = int(self.choose((3, 4, 5, 5, 5, 6, 7, 8)))
        digits = f"{int(self.rng.integers(10**length)):0{length}}"
        if s < 0.24:
            return digits
        return name.capitalize() + " " + digits

    def batch_native(self, count):
        x = np.zeros((count, 1, 32, 192), np.float32)
        ids = np.zeros((count, 18), np.int64)
        text = []
        for i in range(count):
            label, patch = self.choose(self.rows)
            h, w = patch.shape
            x[i, 0] = crop(patch, (0, 0, w, h)) / 255
            text.append(label)
            ids[i, : len(label)] = [1 + ALPHABET.index(c) for c in label]
        return (
            torch.from_numpy(x),
            torch.from_numpy(ids),
            torch.tensor(list(map(len, text))),
            text,
        )

    def mix(self, n):
        a = self.batch_native(n // 2)
        b = self.batch(n - n // 2)
        return tuple(torch.cat((a[i], b[i])) for i in range(3))


def fit(folder, out, report, *, steps=1000, batch=32, seed=806031, lr=0.000115):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    if digest(SOURCE) != SOURCE_ID:
        raise ValueError("unexpected display reader")
    started = time.monotonic()
    train, dev = map(identifiers, crops(folder))
    vocab = words()
    data = Batch(vocab, train, False, seed)
    valid = Batch(vocab, dev, True, seed + 1)
    native = [valid.batch_native(32) for _ in range(12)]
    rendered = [valid.batch(32) for _ in range(12)]
    sample = native[0][0][:6]
    model = onnx.load(SOURCE)
    net = load_net(model)
    report_data = {
        "training": "display verification of document labels",
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "lr": lr,
        "optimizer": "ShiraStep",
        "initial_sha256": SOURCE_ID,
        "native": {
            "train": len(train),
            "validation": len(dev),
            "sha256": digest(folder / "manifest.json"),
        },
        "qa_sha256": CORPORA["qa"][-1],
        "fonts": {f: digest(ROOT / f) for f in FONTS},
        "parameters": sum(p.numel() for p in net.parameters()),
        "transfer_error": parity(net, SOURCE, sample),
        "validation": [],
    }
    opt = optimizer("shira", net.parameters(), lr)
    objective = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    length = torch.full((batch,), 48, dtype=torch.long)
    best = -1
    for step in range(steps + 1):
        if step:
            x, y, k = data.mix(batch)
            for group in opt.param_groups:
                group["lr"] = lr * (
                    0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * step / steps))
                )
            err = objective(net(x).log_softmax(-1).transpose(0, 1), y, length, k)
            opt.zero_grad(set_to_none=True)
            err.backward()
            opt.step()
        if step % 100 == 0 or step in (50, steps):
            a, n = exact(net, native)
            b, m = exact(net, rendered)
            item = {"step": step, "native": a, "n": n, "rendered": b, "m": m}
            if step:
                item["batch_loss"] = round(float(err.detach()), 6)
            report_data["validation"].append(item)
            print(item, round(time.monotonic() - started, 1), flush=True)
            if a + b > best:
                best = a + b
                encoded = onnx.load_from_string(export(net, model))
                encoded.doc_string = (
                    "Shiro document label verification. Input 32 x 192."
                )
                payload = encoded.SerializeToString()
                out.write_bytes(payload)
                report_data.update(
                    best_step=step,
                    max_export_error=parity(net, payload, sample),
                    sha256=digest(out),
                )
            report.write_text(json.dumps(report_data, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--steps", type=int, default=1000)
    a = p.parse_args()
    fit(Path("data/window-table"), a.out, a.report, steps=a.steps)
