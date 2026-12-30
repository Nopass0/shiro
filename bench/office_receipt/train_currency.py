"""Проверка окончания денежного поля. Обучение только на шрифтовой синтетике.

Вход содержит надпись валюты. Доступа к числу или пути исходного документа нет.
Контроль проводится на четырёх отложенных шрифтах и других отвлекающих словах.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import torch
from torch import nn

from bench.window_numbers_train import export
from shira.optim import optimizer
from shira.train_print import Unit, conv

from .train_words import FACES, HELD, ROOT, Generator, sha

CODES = ("", "RUB", "USD", "EUR")
OTHER = [
    "CNY",
    "JPY",
    "KZT",
    "UZS",
    "TRY",
    "EGP",
    "BYN",
    "UAH",
    "RSD",
    "INR",
    "AUD",
    "KGS",
    "RUR",
    "DKK",
    "PLN",
    "AED",
    "NZD",
    "MXN",
    "BRL",
    "VND",
    "CHF",
    "THB",
    "USN",
    "USV",
    "USK",
    "UST",
    "UAH",
    "RUP",
    "KWD",
    "XDR",
    "CNY",
    "CNY",
    "руб.",
    "руб",
    "р.",
    "млн",
    "шт",
    "ндс",
    "ЛИТ",
    "ИТОГ",
    "НАЛ",
    "100",
    "991",
    "2027",
    "3,95",
    "4.00",
    "₽",
    "$",
    "€",
    "РУБ",
    "ЮАН",
    "USA",
    "USO",
    "U5D",
    "URD",
    "EÜR",
    "ERU",
    "EU",
    "EUK",
    "EUA",
    "GBR",
    "RUS",
    "RUL",
    "BUB",
    "RUBB",
    "RUB1",
    "1RUB",
]
TEST_OTHER = [
    "QAR",
    "XAU",
    "ZAR",
    "TWD",
    "IDR",
    "NOK",
    "MNT",
    "ISK",
    "MGA",
    "CAD",
    "TJS",
    "HKD",
    "ILS",
    "CZK",
    "KRW",
    "BHD",
    "UYU",
    "MYR",
    "COP",
    "SAR",
    "CHN",
    "CNH",
    "UES",
    "USE",
    "RUB0",
    "RYB",
    "RUA",
    "RUBZ",
    "US1",
    "EUD",
    "RUBS",
    "VRB",
    "EBR",
    "USDN",
    "нач",
    "топ",
    "акт",
    "ЦЕН",
    "ОПТ",
    "лот",
    "ток",
    "USD-",
    "32.51",
    "2025",
    "183",
    "50",
]
WINDOW = slice(46, 110)


class Codes(Generator):
    def text(self):
        tag = 0
        u = self.rng.random()
        if u < 0.49:
            tag = int(self.rng.integers(1, len(CODES)))
            value = CODES[tag]
        elif u < 0.78:
            value = self.pick(TEST_OTHER if self.held else OTHER)
        elif u < 0.94:
            value = self.pick(CODES[1:])
            k = int(self.rng.integers(3))
            ch = self.pick("ABCDEFGHIJKLMNOPQRSTVWXYZ03589".replace(value[k], ""))
            value = value[:k] + ch + value[k + 1 :]
        else:
            value = "".join(
                self.pick("ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890") for _ in range(3)
            )
            if value in CODES:
                tag = CODES.index(value)
        k = self.rng.random()
        value = value if k < 0.71 else value.lower() if k < 0.9 else value.title()
        return value + self.pick(("", "", ".", ".")), tag

    def batch(self, n):
        x, y = super().batch(n)
        return x[:, :, :, WINDOW].contiguous(), y


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            conv(1, 8, stride=2),
            conv(8, 12, stride=2),
            Unit(12),
            conv(12, 16, stride=2),
            Unit(16),
            nn.AvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(16 * 2 * 4, 32),
            nn.SiLU(),
            nn.Linear(32, len(CODES)),
        )

    def forward(self, x):
        return self.layers(x)


@torch.inference_mode()
def evaluate(net, held):
    net.eval()
    logits = torch.cat([net(x).softmax(-1) for x, _ in held])
    targets = torch.cat([y for _, y in held])
    prob, labels = logits.max(-1)
    good = labels == targets
    accepted = (labels > 0) & (prob >= 0.93)
    return {
        "n": len(good),
        "codes": int((targets > 0).sum()),
        "exact": int(good.sum()),
        "read": int(accepted.sum()),
        "correct": int((accepted & good).sum()),
        "wrong": int((accepted & ~good).sum()),
    }


def train(root, steps=2100, seed=3740183, lr=0.0034, batch=32):
    root.mkdir(parents=True)
    model = root / "receipt_currency.onnx"
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    train = Codes(seed)
    dev = Codes(seed + 1, held=True)
    held = [dev.batch(32) for _ in range(38)]
    net = Model().to(memory_format=torch.channels_last)
    loss = nn.CrossEntropyLoss(label_smoothing=0.004)
    opt = optimizer("shira", net.parameters(), lr)
    history = {
        "task": "Три кода валюты и отказ. Обучение с нуля, без внешних счетов.",
        "classes": CODES,
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "optimizer": "ShiraStep",
        "lr": lr,
        "examples": steps * batch,
        "parameters": sum(p.numel() for p in net.parameters()),
        "fonts": {f: sha(ROOT / f) for f in (*FACES, *HELD)},
        "held": HELD,
        "snapshots": [],
    }
    best = -1e10
    start = time.monotonic()
    for step in range(steps + 1):
        if step:
            net.train()
            x, y = train.batch(batch)
            rate = (
                lr
                * min(1.0, step / 48)
                * (0.08 + 0.46 * (1 + math.cos(math.pi * step / steps)))
            )
            for group in opt.param_groups:
                group["lr"] = rate
            err = loss(net(x), y)
            opt.zero_grad(set_to_none=True)
            err.backward()
            opt.step()
        if step in (0, 100, steps) or step % 200 == 0:
            row = {"step": step, **evaluate(net, held)}
            if step:
                row["batch_loss"] = round(float(err.detach()), 5)
            score = row["correct"] - 12 * row["wrong"]
            print(row, round(time.monotonic() - start, 1), flush=True)
            history["snapshots"].append(row)
            if step and score > best:
                best = score
                history["selected"] = step
                history["parity"] = export(net, model, held[0][0][:5])
                history["sha256"] = sha(model)
            (root / "training.json").write_text(
                json.dumps(history, ensure_ascii=False, indent=2) + "\n",
                encoding="utf8",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--steps", type=int, default=2100)
    args = p.parse_args()
    train(args.root, args.steps)
