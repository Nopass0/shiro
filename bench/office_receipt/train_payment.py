"""Классификация печатной подписи платежа отдельно от чтения суммы и QR."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from bench.window_numbers_train import export
from integrations.office.thermal import WIDTH
from shira.optim import optimizer
from shira.train_print import Unit, conv

from .train_thermal import FACES, HELD, Data
from .train_words import HARD, NOISE, ROOT, evaluate, sha

HEADINGS = ("ИТОГ", "ИТОГО")
PAY = ("БЕЗНАЛИЧНЫМИ", "ЭЛЕКТРОННЫМИ", "НАЛИЧНЫМИ", "БЕЗНАЛИЧНЫЕ", "НАЛИЧНЫЕ", "КАРТОЙ")
TRAPS = (
    "ПОДЫТОГ",
    "ИТОГ НДС",
    "ИТОГ С НДС",
    "ВОЗВРАТ",
    "ИТОГИ",
    "НАЛИЧНЫХ",
    "СУММА НДС",
    "ОПЛАТА НАЛИЧНЫМИ",
    "СДАЧА",
    "БАНКОВСКОЙ",
    "БЕЗ НДС",
    "КАРТА",
    "СВЕДЕНИЯ",
    "ПРЕДОПЛАТА",
    "ЗАДОЛЖЕННОСТЬ",
    "ВЫДАНО",
    "ПОЛУЧЕНО",
    "ПРОДАЖА",
    "ТОВАР",
    "ЗАЛОГ",
    "СУММА",
    "ПЕРЕЧИСЛЕНО",
    "СПИСАНО",
    "РАСХОД",
    "ТЕСТ",
    "ИТОГ СКИДКИ",
    "СКИДКА",
    "УСЛУГИ",
    "АВАНС",
    "ЭЛЕКТРОННЫЙ",
    "ЦЕНА",
    "ОСТАТОК",
    "ПОВТОР",
    "ОБМЕН",
    "КРЕДИТ",
    "ИТО",
    "БОНУСНЫМИ",
    "СУММОЙ",
    "КРЕДИТНЫМИ",
)
NEG = {
    0: tuple(x.upper() for x in (*NOISE, *TRAPS) if x.upper() not in (*PAY, *HEADINGS)),
    1: tuple(x.upper() for x in (*HARD, *TRAPS) if x.upper() not in (*PAY, *HEADINGS)),
}


class Source(Data):
    def text(self):
        r = self.rng
        u = r.random()
        if u < 0.21:
            token = self.pick(HEADINGS)
            tag = 1
        elif u < 0.50:
            token = self.pick(PAY if r.random() < 0.55 else PAY[:3])
            tag = 2
        else:
            tag = 0
            if r.random() < 0.60:
                token = self.pick(NEG[int(self.held)])
            elif r.random() < 0.56:
                token = "".join(
                    self.pick(tuple("АБВГДЕНКОПРСТУЦЩЗИХМЛЫ"))
                    for _ in range(int(r.integers(4, 14)))
                )
            else:
                token = f"{r.integers(1, 9999)}.{r.integers(0, 100):02}"
        case = r.random()
        token = (
            token.lower()
            if case < 0.08
            else token.capitalize()
            if case < 0.15
            else token
        )
        return token + self.pick(("", "", "", ":", ":", " :", ".")), tag

    def batch(self, n):
        ink = np.zeros((n, 1, 28, WIDTH), np.float32)
        answer = []
        for i in range(n):
            for _ in range(16):
                item = self.render()
                if item is not None:
                    break
            else:
                raise ValueError("Нет печати")
            data, tag = item
            h, w = data.shape
            y = (28 - h) // 2
            x = (WIDTH - w) // 2
            ink[i, 0, y : y + h, x : x + w] = data
            answer.append(tag)
        return torch.from_numpy(ink), torch.tensor(answer)


def model():
    return nn.Sequential(
        conv(1, 8, stride=2),
        conv(8, 12, stride=2),
        Unit(12),
        conv(12, 20, stride=2),
        Unit(20),
        nn.AvgPool2d(2),
        nn.Flatten(),
        nn.Linear(20 * 2 * 11, 48),
        nn.SiLU(),
        nn.Linear(48, 3),
    )


def train(output, report, steps=1900, seed=31397811, lr=0.003, batch=36):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    validation = Source(seed + 1, held=True)
    held = [validation.batch(32) for _ in range(32)]
    nets = model().to(memory_format=torch.channels_last)
    learning = Source(seed)
    opt = optimizer("shira", nets.parameters(), lr)
    loss = nn.CrossEntropyLoss(label_smoothing=0.013)
    log = {
        "seed": seed,
        "batch": batch,
        "steps": steps,
        "lr": lr,
        "optimizer": "ShiraStep",
        "parameters": sum(x.numel() for x in nets.parameters()),
        "examples": batch * steps,
        "positive": {"total": HEADINGS, "payment": PAY},
        "synthetic": True,
        "fonts": {f: sha(ROOT / f) for f in (*FACES, *HELD)},
        "validation_fonts": HELD,
        "epochs": [],
    }
    best = float("-inf")
    begin = time.monotonic()
    for step in range(steps + 1):
        if step:
            learning.stage = min(1.0, 0.47 + step / 480.0)
            nets.train()
            x, y = learning.batch(batch)
            for g in opt.param_groups:
                g["lr"] = (
                    lr
                    * min(1.0, step / 55)
                    * (0.08 + 0.46 * (1 + math.cos(math.pi * step / steps)))
                )
            err = loss(nets(x), y)
            opt.zero_grad(set_to_none=True)
            err.backward()
            opt.step()
        if step in (0, 100, steps) or step % 200 == 0:
            row = {"step": step, **evaluate(nets, held)}
            if step:
                row["loss"] = round(float(err.detach()), 6)
            score = row["hit"] - 7 * row["wrong"]
            log["epochs"].append(row)
            print(row, round(time.monotonic() - begin, 1), flush=True)
            if step and score > best:
                best = score
                log["selected"] = step
                log["parity"] = export(nets, output, held[0][0][:9])
                log["sha256"] = sha(output)
            report.write_text(
                json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--steps", type=int, default=1900)
    a = p.parse_args()
    train(a.weights, a.report, a.steps)
