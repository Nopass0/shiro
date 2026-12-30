"""Адаптация чтения печатных сумм, подписей и минуса к курсиву.

Никаких писем и внешних документов. Во время обучения в рендере участвуют
только перечисленные здесь шрифты. Контрольные шрифты выбраны заранее.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch

from bench.window_caption_train import (
    ROOT,
    Batches,
    digest,
    exact,
    glyphs,
    load_net,
    parity,
)
from bench.window_lens_train import export
from integrations.office.receipt_words import LABELS
from shira.optim import optimizer
from shira.quick_ocr import prepare

BASE = Path("models/window_table.onnx")
FINGERPRINT = "052b249a5e437c92342d868149fa6eb997cdb008281c6f128f7b25a05131128b"
FONTS = (
    "noto/NotoSans-Italic.ttf",
    "noto/NotoSans-BoldItalic.ttf",
    "noto/NotoSerif-Italic.ttf",
    "noto/NotoSerif-BoldItalic.ttf",
    "liberation/LiberationSans-Italic.ttf",
    "liberation/LiberationMono-Italic.ttf",
    "liberation/LiberationSerif-Italic.ttf",
    "liberation/LiberationSerif-BoldItalic.ttf",
    "open-sans/OpenSans-Italic.ttf",
    "open-sans/OpenSans-BoldItalic.ttf",
    "dejavu/DejaVuSans-Oblique.ttf",
    "dejavu/DejaVuSerif-Italic.ttf",
    "noto/NotoMono-Regular.ttf",
    "open-sans/OpenSans-Regular.ttf",
    "noto/NotoSans-Regular.ttf",
    "liberation/LiberationSerif-Bold.ttf",
    "dejavu/DejaVuSansMono.ttf",
    "liberation/LiberationSans-Regular.ttf",
)
CHECK = (
    "dejavu/DejaVuSansCondensed-Oblique.ttf",
    "dejavu/DejaVuSerifCondensed-Italic.ttf",
    "open-sans/OpenSans-SemiboldItalic.ttf",
    "liberation/LiberationSans-BoldItalic.ttf",
    "noto/NotoSerif-Bold.ttf",
)
WORDS = (
    "Расходы",
    "Всего за месяц",
    "Касса",
    "Оплата",
    "Заказ",
    "Отменено",
    "Услуги",
    "По строкам",
    "Получено",
    "Внесено",
    "За день",
    "Товаров",
    "Без аванса",
    "С авансом",
    "Остаток долга",
    "Остаток средств",
    "Зачтен аванс",
    "К перечислению",
    "После скидки",
    "Без удержания",
    "Доплата",
    "С учётом аванса",
    "Доход за месяц",
    "За квартал",
    "Конечная сумма",
    "По данным формы",
    "Без скидок",
    "Стоимость работ",
    "Баланс на дату",
    "Долг по аренде",
    "Начислено пособий",
)
MONEY = ("EUR", "USD", "RUB", "руб", "руб.", "руб.", "EUR", "USD", "RUB", "USD")
NOISE = (
    "EUK",
    "RJB",
    "CNY",
    "URA",
    "USN",
    "DEM",
    "RUBR",
    "UZS",
    "AUD",
    "YEN",
    "CHF",
    "AED",
    "NOK",
    "RUR",
    "VND",
    "HNK",
    "KGS",
    "CAD",
    "KZT",
    "RUS",
    "RBL",
    "U3D",
    "U8D",
    "VEF",
)
HELD = (
    "Размер платежа",
    "Сумма к выдаче",
    "Ваш заказ",
    "Стоимость вещей",
    "Скидка за месяц",
    "Оплата труда",
    "Сумма пополнения",
    "Оборот по счету",
    "После вычета",
    "Счёт оплачен",
    "Компенсация",
    "До удержаний",
    "Всего с налогом",
    "К выдаче",
)


class Printed(Batches):
    def __init__(self, valid, seed):
        super().__init__(list(WORDS), valid, seed)
        self.valid = valid
        self.sums = False

    def phrase(self):
        r = self.rng.random()
        self.sums = r < 0.52
        if self.sums:
            n = int(self.rng.integers(10, 95000000))
            sign = self.choose(["-", "-", "", "", ""])
            integer = f"{n // 100:,}".replace(",", self.choose(["", "", " "]))
            amount = f"{sign}{integer}{self.choose('.,')}{n % 100:02d}"
            if self.rng.random() < 0.25:
                return amount
            code = self.choose(NOISE if self.rng.random() < 0.21 else MONEY)
            if not code.endswith(".") and self.rng.random() < 0.3:
                code += "."
            if self.rng.random() < 0.11:
                return code
            return (amount + " " + code)[:18]
        if r < 0.86:
            phrase = self.choose(HELD if self.valid else (*WORDS, *LABELS[1:]))
            if not self.valid and self.rng.random() < 0.22:
                phrase += " " + self.choose(
                    ["плюс", "А", "Б", "дня", "на дом", "компании", "по плану", "услуг"]
                )
            if self.rng.random() < 0.34:
                phrase += ":"
        elif r < 0.92:
            phrase = (
                self.choose(
                    (
                        "Разница",
                        "План",
                        "График",
                        "Статус",
                        "Расчёт",
                        "Склад",
                        "Код",
                        "Заявка",
                    )
                )
                + " "
                + str(self.rng.integers(1, 100))
            )
        else:
            symbols = self.choose(
                (
                    "абвгдежзийклмнопрстуфхцчшщъыьэюя",
                    "abcdefghijklmnopqrstuvwxyz",
                    "0123456789",
                )
            )
            phrase = "".join(
                self.choose(symbols) for _ in range(self.rng.integers(4, 12))
            )
        return phrase[:18].strip()

    def image(self, phrase):
        f = self.choose(CHECK if self.valid else FONTS)
        rng = self.rng
        face = glyphs(f, int(rng.integers(14, 37)))
        self.canvas.paste(0, (0, 0, *self.canvas.size))
        self.draw.text((8, 48), phrase, font=face, anchor="ls", fill=255)
        l, t, r, b = self.canvas.getbbox()
        pad = int(rng.integers(3, 6))
        ink = np.asarray(self.canvas.crop((l - pad, t - pad, r + pad, b + pad)))
        if rng.random() < 0.35:
            ink = cv2.resize(
                ink, None, fx=rng.uniform(0.78, 1.12), fy=rng.uniform(0.81, 1.16)
            )
        if rng.random() < 0.26:
            ink = cv2.GaussianBlur(ink, (3, 3), rng.uniform(0.35, 0.75))
        return prepare(
            ink,
            (0, 0, ink.shape[1], ink.shape[0]),
            self.choose([18, 19, 21, 22, 23, 24]),
            178,
        )


class Thin(Printed):
    """Меняем контраст тонких штрихов. Тексты и шрифты как в исходном опыте."""

    def image(self, phrase):
        view = super().image(phrase)
        if view is None:
            return None
        if self.valid or self.rng.random() < 0.68:
            # Переключение между серым текстом и неоднородной толщиной чернил.
            # В выборку для подбора весов не входят страницы из invoice_scale.
            gamma = self.rng.uniform(1.2, 2.9)
            view = np.uint8(np.rint(255 * (view.astype(np.float32) / 255) ** gamma))
            if self.rng.random() < 0.74:
                erosion = cv2.erode(view, np.ones((3, 1), np.uint8))
                p = self.rng.uniform(0.20, 0.65)
                view = cv2.addWeighted(view, 1 - p, erosion, p, 0)
        return view


def train(out, steps, seed=4920781, n=24, lr=0.000095, *, thin=False):
    out.mkdir()
    base = Path("models/receipt_invoice.onnx") if thin else BASE
    fp = (
        "5645b44e2eb56ff8a4e3d73211434aecef45936fbd373b1c84a35c3efd839cbe"
        if thin
        else FINGERPRINT
    )
    if digest(base) != fp:
        raise ValueError("Изменена исходная модель")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    samples = Thin if thin else Printed
    stream = samples(False, seed)
    dev = samples(True, seed + 1)
    trials = [dev.batch(n) for _ in range(32)]
    first = trials[0][0][:6]
    graph = onnx.load(base)
    net = load_net(graph)
    report = {
        "source": "Синтетические шрифты и произвольные числа. Выбор по точному чтению всей строки.",
        "base": fp,
        "optimizer": "ShiraStep",
        "lr": lr,
        "seed": seed,
        "batch": n,
        "steps": steps,
        "examples": steps * n,
        "parameters": sum(p.numel() for p in net.parameters()),
        "fonts": {p: digest(ROOT / p) for p in (*FONTS, *CHECK)},
        "held": CHECK,
        "parity": parity(net, base, first),
        "validation": [],
    }
    if thin:
        report["source"] = (
            "Повышение контраста и имитация тонкой засечки только на исходном наборе шрифтов."
        )
    opt = optimizer("shira", net.parameters(), lr)
    loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    lengths = torch.full((n,), 48, dtype=torch.long)
    best = -1
    start = time.monotonic()
    for step in range(steps + 1):
        if step:
            net.train()
            x, y, target, _ = stream.batch(n)
            rate = (
                lr
                * min(1, step / 45)
                * (0.30 + 0.35 * (1 + math.cos(math.pi * step / steps)))
            )
            for group in opt.param_groups:
                group["lr"] = rate
            error = loss(net(x).log_softmax(-1).transpose(0, 1), y, lengths, target)
            opt.zero_grad(set_to_none=True)
            error.backward()
            opt.step()
        if step % 100 == 0 or step == steps:
            net.eval()
            good, m = exact(net, trials)
            line = {"step": step, "correct": good, "n": m}
            if step:
                line["batch_loss"] = round(float(error.detach()), 6)
            report["validation"].append(line)
            print(line, round(time.monotonic() - start, 1), flush=True)
            if good > best:
                best = good
                packet = export(net, graph)
                report["selected"] = step
                report["export_error"] = max(
                    parity(net, packet, first[:, :, :, :w]) for w in (80, 144, 192)
                )
                model = out / "receipt_invoice.onnx"
                model.write_bytes(packet)
                report["sha256"] = digest(model)
            (out / "training.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--steps", type=int, default=1550)
    p.add_argument("--thin", action="store_true")
    args = p.parse_args()
    if args.thin:
        train(args.folder, args.steps, seed=7359460, lr=0.000075, thin=True)
    else:
        train(args.folder, args.steps)
