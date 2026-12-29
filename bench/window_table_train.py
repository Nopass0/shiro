"""Adapt only the table reader from native development forms and rendered cells.

The explicit dev allow-list excludes all held and replay identifiers. No runtime
code or click policy has access to transcripts, screen layout or task labels.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date, timedelta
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
from bench.window_compare_collect import examples
from bench.window_lens_train import SOURCE, WEIGHTS, export
from scripts.get_data import CORPORA
from shira.optim import optimizer
from shira.quick_ocr import prepare
from shira.window_units import SYMBOLS


def crops(folder):
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    cases = list(examples())
    if (
        meta["partition"] != "dev"
        or meta["synthetic"] is not True
        or len(meta["samples"]) != len(cases)
    ):
        raise ValueError("expected complete Win32 development set")
    training, validation = [], []
    for i, (item, case) in enumerate(zip(meta["samples"], cases, strict=True)):
        name = f"example-{i:03}.png"
        path = folder / name
        if (
            item["name"] != name
            or tuple(item["fixture"]) != case
            or digest(path) != item["sha256"]
        ):
            raise ValueError("development sample mismatch")
        subset = validation if case[0] % 5 == 0 else training
        gray = cv2.imdecode(
            np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE
        )
        if gray is None or not (
            200 < gray.shape[0] <= 720 and 300 < gray.shape[1] <= 960
        ):
            raise ValueError("broken Win32 image")
        for idx, row in enumerate([item["headers"], *item["cells"]]):
            for col, (l, t, r, b, text) in enumerate(row):
                if not (0 <= t < b < len(gray) and 0 <= l < r <= gray.shape[1]):
                    continue
                value = text.lower().replace("ё", "е")
                if not 1 <= len(value) <= 18 or not set(value) <= set(SYMBOLS):
                    continue
                # Omit the one-pixel list border on each side.
                box = (l + 2, t + 1, r - 2, b - 1)
                patch = gray[box[1] : box[3], box[0] : box[2]].copy()
                role = (
                    "header"
                    if not idx
                    else ("id", "date", "total", "name")[
                        (item["columns"] + [col]).index(col)
                    ]
                )
                subset.append((role, value, patch))
    return training, validation


class Tables(Batches):
    def __init__(self, vocab, native, valid, seed):
        super().__init__(vocab, valid, seed)
        self.native = native
        self.valid = valid

    def phrase(self):
        r = self.rng.random()
        if r < 0.22:
            return super().phrase()
        if r < 0.56:
            name = self.choose(self.choose((self.en, self.ru))).capitalize()[:8]
            digits = str(int(self.rng.integers(100000000, 1000000000)))
            return name + " " + digits[: int(self.rng.integers(3, 10))]
        if r < 0.73:
            day = date(1990, 1, 1) + timedelta(days=int(self.rng.integers(30000)))
            return day.strftime(self.choose(("%Y-%m-%d", "%d.%m.%Y")))
        if r < 0.91:
            cost = int(self.rng.integers(100, 10000000))
            total = f"{cost:,}".replace(",", self.choose((" ", " ", "")))
            sign = self.choose(("", "", "", "-", "-"))
            unit = self.choose(("", "", " €", " $", " ₽"))
            return f"{sign}{total}{self.choose('.,')}{int(self.rng.integers(100)):02d}{unit}"
        return str(int(self.rng.integers(100, 100000000)))

    def native_batch(self, count):
        x = np.zeros((count, 1, 32, 192), np.float32)
        ids = np.zeros((count, 18), np.int64)
        text = []
        for i in range(count):
            for _ in range(12):
                role, label, image = self.choose(self.native)
                if not self.valid and role == "name" and self.rng.random() < 0.8:
                    continue
                height = self.choose((17, 19, 20, 22, 24, 25, 27))
                patch = prepare(image, (0, 0, image.shape[1], len(image)), height, 178)
                if patch is not None:
                    break
            else:
                raise ValueError("native samples are unreadable")
            h, w = patch.shape
            y = (32 - h) // 2
            x[i, 0, y : y + h, 5 : 5 + w] = patch / 255
            text.append(label)
            ids[i, : len(label)] = [SYMBOLS.index(c) + 1 for c in label]
        return (
            torch.from_numpy(x),
            torch.from_numpy(ids),
            torch.tensor(list(map(len, text))),
            text,
        )

    def blend(self, n):
        a = self.native_batch(n // 2)
        b = self.batch(n - n // 2)
        return tuple(torch.cat((a[i], b[i])) for i in range(3))


def train(folder, out, report, *, steps=1400, batch=32, seed=108536, lr=9e-5):
    start = time.monotonic()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    if digest(SOURCE) != WEIGHTS:
        raise ValueError("expected window_caption.onnx")
    training, dev = crops(folder)
    vocab = words()
    stream = Tables(vocab, training, False, seed)
    fixed = Tables(vocab, dev, True, seed + 1)
    valid = [fixed.native_batch(32) for _ in range(24)]
    random = [fixed.batch(32) for _ in range(24)]
    reference = valid[0][0][:6]
    model = onnx.load(SOURCE)
    net = load_net(model)
    log = {
        "model": "table-ctc-1",
        "seed": seed,
        "batch": batch,
        "steps": steps,
        "lr": lr,
        "optimizer": "ShiraStep",
        "native": {
            "train": len(training),
            "validation": len(dev),
            "sha256": digest(folder / "manifest.json"),
        },
        "qa_sha256": CORPORA["qa"][-1],
        "fonts": {f: digest(ROOT / f) for f in FONTS},
        "initial_sha256": WEIGHTS,
        "parameters": sum(p.numel() for p in net.parameters()),
        "transfer_error": parity(net, SOURCE, reference),
        "validation": [],
    }
    opt = optimizer("shira", net.parameters(), lr)
    loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    full = torch.full((batch,), 48, dtype=torch.long)
    best = -1
    for step in range(steps + 1):
        if step:
            x, y, length = stream.blend(batch)
            error = loss(net(x).log_softmax(-1).transpose(0, 1), y, full, length)
            opt.zero_grad(set_to_none=True)
            error.backward()
            opt.step()
        if step in (0, 50, steps) or step % 100 == 0:
            a, n = exact(net, valid)
            b, m = exact(net, random)
            point = {"step": step, "native": a, "n": n, "generated": b, "m": m}
            if step:
                point["batch_loss"] = round(float(error.detach()), 6)
            log["validation"].append(point)
            print(point, "seconds", round(time.monotonic() - start, 1), flush=True)
            if a + b > best:
                best = a + b
                data = export(net, model)
                log["best_step"] = step
                log["max_export_error"] = max(
                    parity(net, data, reference[:, :, :, :width])
                    for width in (80, 144, 192)
                )
                out.write_bytes(data)
                log["sha256"] = digest(out)
            report.write_text(json.dumps(log, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--steps", type=int, default=1400)
    args = parser.parse_args()
    train(args.folder, args.out, args.report, steps=args.steps)
