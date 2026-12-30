"""Повторное обучение CTC без снимков или текстовых полей в журнале.

Обратная развёртка линейных операций нашего экспорта в исходную сеть.
Точное совпадение с предобученным ONNX проверяется до первого обновления.
Числа из разрешённого открытого train дополнены синтетическими оттисками
и ловушками на знак. На выходе — новая компактная ONNX и агрегаты.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from onnx import numpy_helper
from torch import nn

from bench.window_numbers_train import export
from integrations.office.thermal import CHARS, HEIGHT, WIDTH, Thermal
from shira.optim import optimizer

from .public import MODEL, REVISION, SPLITS
from .train_thermal import Data, FineReader, measure, sha


@torch.no_grad()
def recover(source, sample):
    """По порядку свёрток в собственном экспорте, без привязки к именам."""
    graph = onnx.load(source, load_external_data=False).graph
    weights = {x.name: numpy_helper.to_array(x) for x in graph.initializer}
    ops = [op for op in graph.node if op.op_type == "Conv"]
    net = FineReader().to(memory_format=torch.channels_last).eval()
    layers = [layer for layer in net.modules() if isinstance(layer, nn.Conv2d)]
    norms = [layer for layer in net.modules() if isinstance(layer, nn.BatchNorm2d)]
    if len(layers) != len(ops) or len(norms) != len(ops) - 1:
        raise ValueError("Не тот формат сети")
    for i, (layer, op) in enumerate(zip(layers, ops, strict=True)):
        w, b = [torch.from_numpy(weights[tag].copy()) for tag in op.input[1:]]
        layer.weight.copy_(w)
        if i == len(norms):
            layer.bias.copy_(b)
        else:
            norm = norms[i]
            norm.weight.fill_(math.sqrt(1.0 + norm.eps))
            norm.bias.copy_(b)
    cpu = Thermal(source).net.run(None, {"ink": sample.numpy()})[0]
    error = float(np.max(np.abs(cpu - net(sample).numpy())))
    if not error < 0.001:
        raise ValueError("Восстановление неэквивалентно исходнику")
    return net, error


class Mixed(Data):
    def __init__(self, seed, path, paper):
        super().__init__(seed)
        self.paper = paper
        self.dense = True
        self.real = []
        self.draws = 0
        self.info = {}
        if path is None:
            return
        with np.load(path, allow_pickle=False) as data:
            self.info = json.loads(str(data["info"]))
            s = self.info
            if (s["source"], s["revision"], s["split"], s["annotations_sha256"]) != (
                MODEL,
                REVISION,
                "train",
                SPLITS["train"],
            ):
                raise ValueError("Неизвестный источник")
            digest = hashlib.sha256()
            for key in ("ink", "labels", "shapes"):
                digest.update(data[key].tobytes())
            self.info["maps_sha256"] = digest.hexdigest()
            for image, text, (h, w) in zip(
                data["ink"], data["labels"], data["shapes"], strict=True
            ):
                if not re.fullmatch(r"(?:ИТОГО?|=?[0-9]{1,7}[.,][0-9]{2})", str(text)):
                    raise ValueError("Содержимое не прошло проверку")
                self.real.append((image[:h, :w].copy(), str(text)))
        if len(self.real) < 32:
            raise ValueError("Слишком мало фрагментов")

    def render(self):
        r = self.rng
        if self.real and r.random() < self.paper:
            img, text = self.pick(self.real)
            h, w = img.shape
            variant = True
            self.draws += 1
        else:
            source = super().render()
            if source is None or r.random() < 0.47:
                return source
            ink, text = source
            img = np.uint8((ink * 255).round())
            h, w = img.shape
            variant = False
        # Изменяем очертания печати, а не формат строки. В частности,
        # шум и случайная толщина полосы термоголовки на синтетике.
        if not variant:
            press = int(r.integers(1, 3))
            if r.random() < 0.5:
                img = cv2.resize(
                    img,
                    (max(6, round(w * 0.69)), max(8, round(h * 0.74))),
                    interpolation=cv2.INTER_AREA,
                )
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
            img = cv2.dilate(img, np.ones((press, 1), np.uint8))
        scale = min(r.uniform(17, 25) / h, (WIDTH - 12) / w)
        ww = min(WIDTH - 12, max(8, round(w * scale * r.uniform(0.83, 1.18))))
        hh = min(HEIGHT - 4, max(9, round(h * scale)))
        img = cv2.resize(img, (ww, hh))
        dx, dy = r.uniform(-0.04, 0.04, size=2)
        original = np.float32([[0, 0], [ww - 1, 0], [ww - 1, hh - 1], [0, hh - 1]])
        target = original + np.float32([2, 1])
        target[:, 0] += np.float32([-1, -1, 1, 1]) * (dx * hh)
        target[:, 1] += np.float32([-1, 1, 1, -1]) * np.clip(dy * ww, -1.0, 1.0)
        img = cv2.warpPerspective(
            img, cv2.getPerspectiveTransform(original, target), (ww + 4, hh + 2)
        )
        if r.random() < 0.5:
            img = cv2.GaussianBlur(img, (3, 3), r.uniform(0.22, 0.7))
        if r.random() < (0.11 if variant else 0.44):
            img = np.uint8(img > r.uniform(68, 144)) * 255
        img = (
            np.clip(
                img + r.normal(0, r.uniform(0.0, 6.0), size=img.shape), 0, 255
            ).astype("f")
            / 255
        )
        return img, text


def fit(
    source,
    output,
    report,
    data=None,
    steps=960,
    batch=28,
    seed=631609,
    rate=0.00031,
    paper=0.27,
):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    dev = Data(seed + 1, True)
    held = [dev.batch(40) for _ in range(24)]
    sample = held[0][0][:8]
    net, err = recover(source, sample)
    train = Mixed(seed, data, paper)
    opt = optimizer("shira", net.parameters(), rate)
    loss = nn.CTCLoss(blank=0, zero_infinity=True, reduction="none")
    lengths = torch.full((batch,), WIDTH // 4, dtype=torch.long)
    log = {
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "lr": rate,
        "teacher": sha(source),
        "optimizer": "ShiraStep",
        "alphabet": CHARS,
        "parameters": sum(p.numel() for p in net.parameters()),
        "frozen_bn": True,
        "mixture": train.info,
        "probability": paper if train.real else 0.0,
        "import_parity": err,
        "epochs": [],
    }
    # Выбирается заранее установленная продолжительность. Промежуточные
    # оценки на независимых искусственных данных только для диагностики.
    start = time.monotonic()
    for i in range(steps + 1):
        if i:
            net.eval()
            x, y, sizes, _ = train.batch(batch)
            for group in opt.param_groups:
                group["lr"] = (
                    rate
                    * min(1.0, i / 50)
                    * (0.04 + 0.96 * 0.5 * (1 + math.cos(math.pi * i / steps)))
                )
            terms = loss(net(x).log_softmax(-1).transpose(0, 1), y, lengths, sizes)
            err = (terms / sizes.clamp_min(4)).mean()
            opt.zero_grad(set_to_none=True)
            err.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
        if i % 160 == 0 or i in (50, steps):
            row = dict(step=i, **measure(net, held, True))
            if i:
                row["loss"] = round(float(err.detach()), 6)
            log["epochs"].append(row)
            log["train_draws"] = train.draws
            print(row, round(time.monotonic() - start, 1), flush=True)
            if i == steps:
                log["parity"] = export(net, output, sample)
                log["sha256"] = sha(output)
            report.write_text(
                json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--steps", type=int, default=960)
    a = p.parse_args()
    fit(a.source, a.output, a.report, a.data, a.steps)
