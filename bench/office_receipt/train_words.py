"""Небольшой проверяющий классификатор строк с шумом, ракурсом и узкой печатью."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn

from bench.window_numbers_train import export
from integrations.office.receipt_words import HEIGHT, LABELS, WIDTH, patch
from shira.optim import optimizer
from shira.train_print import Unit, conv

ROOT = Path("/usr/share/fonts/truetype")
FACES = tuple(
    f"{family}/{name}{weight}.ttf"
    for family, prefix, regular in (
        ("dejavu", "DejaVu", ""),
        ("liberation", "Liberation", "-Regular"),
    )
    for name in (
        [prefix + "Sans", prefix + "Serif", prefix + "SansMono"]
        if family == "dejavu"
        else [prefix + "Sans", prefix + "Mono", prefix + "Serif"]
    )
    for weight in (regular, "-Bold")
) + (
    "open-sans/OpenSans-Regular.ttf",
    "open-sans/OpenSans-Bold.ttf",
    "open-sans/OpenSans-CondBold.ttf",
    "noto/NotoSerif-Regular.ttf",
    "noto/NotoSans-Bold.ttf",
)
HELD = (
    "dejavu/DejaVuSansCondensed.ttf",
    "noto/NotoSerif-Bold.ttf",
    "open-sans/OpenSans-Semibold.ttf",
    "noto/NotoSans-Regular.ttf",
)
NOISE = [
    "Всего позиций",
    "Итого по услугам",
    "К оплате за месяц",
    "К оплате за март",
    "На дату",
    "Оплата",
    "Покупка",
    "Сумма доставки",
    "Ваш заказ",
    "Чек",
    "Товар",
    "СУММА НДС",
    "Наименование",
    "Товаров",
    "Работы",
    "Цена",
    "Шт",
    "Дата",
    "Возврат оплаты",
    "В том числе",
    "Материалы",
    "Пошлина",
    "Налог",
    "По карте",
    "Стр.",
    "Рубли",
    "Номер",
    "Предоплата",
    "Выдано",
    "Номер заказа",
    "Итого по заказу",
    "Итого за год",
    "Итого со скидкой",
    "Всего наименований",
    "Возврат долга",
    "Сумма чека без НДС",
    "Задаток",
    "Общий итог",
    "Оплачено ранее",
    "Транспортные услуги",
    "Всего по строкам",
    "Итого за апрель",
    "Итоги",
    "Налоговая ставка",
    "Сумма после скидки",
    "Промежуточный итог",
    "Позиция",
    "Сервис",
    "Услуга",
    "Кассир",
    "Касса",
    "Метро",
    "Начислено ранее",
    "руб",
    "ИНН",
    "Выручка",
    "тариф",
    "Сумма аванса",
    "Количество",
    "Кассовый чек",
    "Внесено",
    "Без НДС",
    "Итого 20%",
    "Со скидкой",
    "Стоимость",
    "Итого по карте",
    "Уже оплачено",
    "Оборот",
    "Остаток долга",
    "Копия",
    "Сумма возврата",
    "Сумма НДС 20%",
    "Магазин",
    "УСН",
    "Аванс",
    "Сумма расчёта",
]
HARD = [
    "Оплата наличными",
    "К возврату сегодня",
    "Включая НДС",
    "Ваша скидка",
    "Итого по счёту",
    "Итоговая цена",
    "Всего без скидки",
    "Сумма заказа",
    "К оплате наличными",
    "Льготы",
    "Номер операции",
    "Фискальный чек",
    "Осталось",
    "Безналичный расчёт",
    "Переплата",
    "Время",
    "Расходы",
    "Налоги",
    "Налоговая сумма",
    "Сальдо",
    "Суммарно",
    "Цена за шт",
    "Итого за период",
    "Закрыто",
    "Сумма банковской картой",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=2048)
def font(name, size):
    return ImageFont.truetype(str(ROOT / name), size)


class Labels(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv(1, 10, stride=2),
            conv(10, 16, stride=2),
            Unit(16),
            conv(16, 28, stride=(2, 1)),
            Unit(28),
            conv(28, 36, stride=(2, 2)),
            Unit(36),
            nn.AvgPool2d((2, 2)),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(36 * 10, 92), nn.SiLU(), nn.Linear(92, len(LABELS))
        )

    def forward(self, x):
        return self.head(self.features(x))


class Generator:
    def __init__(self, seed, held=False):
        self.rng = np.random.default_rng(seed)
        self.held = held
        self.surface = Image.new("L", (650, 82), 0)
        self.painter = ImageDraw.Draw(self.surface)

    def pick(self, entries):
        return entries[int(self.rng.integers(len(entries)))]

    def text(self):
        rng = self.rng
        if rng.random() < 0.29:
            tag = 0
            if rng.random() < 0.2:
                raw = f"{rng.integers(1, 99999)}.{rng.integers(0, 100):02d}"
            elif rng.random() < 0.19:
                raw = (
                    self.pick(LABELS[1:])
                    + " "
                    + self.pick(
                        (
                            "картой",
                            "позиций",
                            "услуг",
                            "вчера",
                            "по строкам",
                            "аванс",
                            "по",
                        )
                    )
                )
            else:
                raw = self.pick(HARD if self.held else NOISE)
        else:
            tag = int(rng.integers(1, len(LABELS)))
            raw = LABELS[tag]
        case = rng.random()
        raw = raw.upper() if case < 0.59 else raw.lower() if case < 0.68 else raw
        return raw + self.pick(("", "", "", ":", ":", " :", ".")), tag

    def render(self):
        rng = self.rng
        raw, tag = self.text()
        name = self.pick(HELD if self.held else FACES)
        f = font(
            name,
            int(
                rng.choice([15, 19, 25, 32, 41, 48])
                if self.held
                else rng.integers(13, 49)
            ),
        )
        self.surface.paste(0, (0, 0, *self.surface.size))
        self.painter.text((5, 3), raw, fill=255, font=f, anchor="lt")
        w = min(648, int(f.getlength(raw)) + 10)
        im = np.asarray(self.surface)[:63, :w]
        x, y, a, b = cv2.boundingRect(im)
        if a < 4 or b < 4 or x + a >= 647:
            return None
        ink = im[y : y + b, x : x + a]
        # Оптические искажения не зависят от класса. Рабочая высота
        # при меньшем разрешении намеренно меньше номинального шрифта.
        h = int(rng.integers(11, 34))
        w = round(a * h / b * rng.uniform(0.72, 1.27))
        source = cv2.resize(ink, (max(9, w), h), interpolation=cv2.INTER_AREA)
        if rng.random() < 0.25:
            source = cv2.dilate(source, np.ones(self.pick(((1, 2), (2, 1))), np.uint8))
        pad = 6
        source = np.pad(source, ((pad, pad), (pad, pad)))
        h, w = source.shape
        if rng.random() < 0.67:
            d = rng.uniform(-0.12, 0.12, size=4) * (h - pad * 2)
            pts = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
            corners = pts.copy()
            corners[:, 1] += d
            corners[:, 0] += rng.uniform(-1.3, 1.3, size=4)
            source = cv2.warpPerspective(
                source, cv2.getPerspectiveTransform(pts, corners), (w, h)
            )
        if rng.random() < 0.56:
            source = cv2.GaussianBlur(source, (3, 3), rng.uniform(0.32, 0.98))
        if rng.random() < 0.27:
            source = np.uint8(source > rng.uniform(49, 158)) * 255
        if rng.random() < 0.33:
            source = cv2.convertScaleAbs(
                source.astype("f")
                + rng.normal(0, rng.uniform(2, 19), size=(h, w)).astype("f")
            )
        return patch(source, (0, 0, w, h), int(rng.integers(16, 24))), tag

    def batch(self, n):
        x = np.zeros((n, 1, HEIGHT, WIDTH), np.float32)
        y = np.zeros(n, dtype=np.int64)
        for i in range(n):
            for _ in range(12):
                result = self.render()
                if result is not None and result[0] is not None:
                    break
            else:
                raise RuntimeError("Рендер не удался")
            x[i, 0], y[i] = result
        return torch.from_numpy(x), torch.from_numpy(y)


@torch.inference_mode()
def evaluate(net, batches):
    net.eval()
    actual = torch.cat([net(x).softmax(-1) for x, _ in batches])
    labels = torch.cat([y for _, y in batches])
    score, guess = actual.max(-1)
    guard = (score >= 0.90) & (guess > 0)
    same = labels == guess
    return {
        "n": len(labels),
        "exact": int(same.sum()),
        "read": int(guard.sum()),
        "unknown_labels": int((labels == 0).sum()),
        "hit": int((guard & same).sum()),
        "wrong": int((guard & ~same).sum()),
    }


def fit(output, report, steps=2900, batch=36, seed=679125, rate=0.003):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    dev = Generator(seed + 1, held=True)
    held = [dev.batch(40) for _ in range(20)]
    train = Generator(seed)
    net = Labels().to(memory_format=torch.channels_last)
    opt = optimizer("shira", net.parameters(), rate)
    loss = nn.CrossEntropyLoss(label_smoothing=0.012)
    best = float("-inf")
    log = {
        "optimizer": "ShiraStep",
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "lr": rate,
        "labels": LABELS,
        "examples": steps * batch,
        "parameters": sum(p.numel() for p in net.parameters()),
        "fonts": {n: sha(ROOT / n) for n in (*FACES, *HELD)},
        "held_fonts": HELD,
        "epochs": [],
    }
    begin = time.monotonic()
    for step in range(steps + 1):
        if step:
            net.train()
            x, y = train.batch(batch)
            for g in opt.param_groups:
                g["lr"] = (
                    rate
                    * min(1.0, step / 65)
                    * (0.08 + 0.92 * 0.5 * (1 + math.cos(math.pi * step / steps)))
                )
            err = loss(net(x), y)
            opt.zero_grad(set_to_none=True)
            err.backward()
            opt.step()
        if step in (0, 100, steps) or step % 250 == 0:
            row = {"step": step, **evaluate(net, held)}
            if step:
                row.update(loss=round(float(err.detach()), 6))
            print(row, round(time.monotonic() - begin, 1), flush=True)
            log["epochs"].append(row)
            quality = row["hit"] - row["wrong"] * 4
            if quality > best and step:
                best = quality
                log["selected"] = step
                log["parity"] = export(net, output, held[0][0][:7])
                log["sha256"] = sha(output)
            report.write_text(
                json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--steps", type=int, default=2900)
    args = p.parse_args()
    fit(args.weights, args.report, steps=args.steps)


if __name__ == "__main__":
    main()
