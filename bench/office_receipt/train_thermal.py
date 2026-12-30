"""Обучение чтению узких кассовых сумм со знаком «=» на искусственной печати."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

from bench.window_numbers_train import Reader as Base
from bench.window_numbers_train import export
from integrations.office.thermal import CHARS, HEIGHT, WIDTH, decode, patch
from shira.optim import optimizer
from shira.train_print import SmallReader

from .train_words import HARD, NOISE, ROOT, font, sha

FACES = (
    "dejavu/DejaVuSansMono.ttf",
    "dejavu/DejaVuSansMono-Bold.ttf",
    "liberation/LiberationMono-Regular.ttf",
    "liberation/LiberationMono-Bold.ttf",
    "dejavu/DejaVuSans.ttf",
    "dejavu/DejaVuSans-Bold.ttf",
    "liberation/LiberationSans-Regular.ttf",
    "liberation/LiberationSans-Bold.ttf",
    "open-sans/OpenSans-CondBold.ttf",
    "noto/NotoSansMono-Regular.ttf",
)
HELD = (
    "noto/NotoSansMono-Bold.ttf",
    "noto/NotoMono-Regular.ttf",
    "dejavu/DejaVuSansCondensed.ttf",
    "open-sans/OpenSans-Regular.ttf",
)


class Reader(Base):
    def __init__(self):
        super().__init__()
        self.net[-1] = nn.Conv2d(48, len(CHARS) + 1, 1)


class FineReader(SmallReader):
    def __init__(self):
        super().__init__()
        self.net[-1] = nn.Conv2d(96, len(CHARS) + 1, 1)


class Data:
    def __init__(self, seed, held=False):
        self.rng = np.random.default_rng(seed)
        self.held = held
        self.stage = 1.0
        self.dense = False
        self.drawn = Image.new("L", (800, 91), 0)
        self.paint = ImageDraw.Draw(self.drawn)

    def pick(self, entries):
        return entries[int(self.rng.integers(len(entries)))]

    def text(self):
        r = self.rng
        chance = r.random()
        if chance < 0.18:
            tag = self.pick(("ИТОГ", "ИТОГО"))
            drawn = tag if r.random() < 0.86 else tag.capitalize()
            return drawn + self.pick(("", "", "", ":")), tag
        if chance < 0.18 + 0.15 * self.stage:
            if r.random() < 0.65:
                word = self.pick(
                    (
                        *(HARD if self.held else NOISE),
                        "ИТОГИ",
                        "ИТОГО НДС",
                        "ЧЕК",
                        "ИТОГ 10%",
                        "ИТОГ С НДС",
                        "ИТОГО К ОПЛАТЕ",
                        "ПОДЫТОГ",
                        "НАЛОГ",
                        "ИТОГ НДС",
                        "КАРТОЙ",
                        "СДАЧА",
                    )
                )
            else:
                word = str(r.integers(10000, 9999999))
            word = word[:13].upper()
            if self.dense:
                # CTC получает временную позицию и для непригодных знаков.
                # Один общий # на 13 иных символов нарушает выравнивание.
                return word, "".join(s if s in CHARS else "#" for s in word)
            return word, "#"
        number = str(r.integers(10 ** int(r.integers(1, 7))))
        sep = "....,"
        suf = str(r.integers(0, 100)).zfill(2)
        prefix = self.pick(("=", "=", "=", "=", "=", "-", "-", "+", "", "", "", ""))
        s = number + self.pick(sep) + suf
        if chance > 1.0 - 0.045 * self.stage:
            s = number + self.pick(("..", ",,", ":", "*", "/")) + suf
            return prefix + s, "".join(
                c if c in CHARS else "#" for c in prefix + s
            ) if self.dense else "#"
        if r.random() < 0.12:
            prefix = prefix + " "
        return prefix + s, (prefix + s).strip().replace(" ", "")

    def render(self):
        r = self.rng
        text, expected = self.text()
        faces = HELD if self.held else FACES
        name = self.pick(
            faces if r.random() < 0.36 else faces[:2] if self.held else faces[:4]
        )
        size = int(r.integers(14, 48))
        face = font(name, size)
        self.drawn.paste(0, (0, 0, *self.drawn.size))
        self.paint.text((4, 6), text, fill=255, font=face, anchor="lt")
        w = int(min(face.getlength(text) + 10, 798))
        source = np.asarray(self.drawn)[:69, :w]
        x, y, w, h = cv2.boundingRect(source)
        if h < 8 or w < 5:
            return None
        ink = source[y : y + h, x : x + w]
        # Смена шага принтера. Неоднородная термобумага и смаз.
        h0 = int(r.integers(12, 37))
        w0 = max(10, round(w / h * h0 * r.uniform(0.82 - 0.28 * self.stage, 1.12)))
        crop = cv2.resize(ink, (w0, h0), interpolation=cv2.INTER_AREA)
        if r.random() < 0.16 + 0.37 * self.stage:
            crop = cv2.dilate(
                crop, np.ones(self.pick(((1, 2), (2, 1), (2, 2))), np.uint8)
            )
        angle = float(r.uniform(-0.095, 0.095)) * self.stage
        dy = angle * w0
        margin = round(r.uniform(0.1, 0.36) * h0 + abs(dy) * 0.5)
        w1 = w0 + 12
        h1 = h0 + 2 * margin
        orig = np.float32([[0, 0], [w0 - 1, 0], [w0 - 1, h0 - 1], [0, h0 - 1]])
        dest = orig + np.float32((6, margin))
        dest[:, 0] += r.uniform(-0.06, 0.06, size=4) * h0
        dest[:, 1] += (
            r.uniform(-0.06, 0.06, size=4) * h0
            + np.float32((-0.5, 0.5, 0.5, -0.5)) * dy
        )
        ink = cv2.warpPerspective(
            crop, cv2.getPerspectiveTransform(orig, dest), (w1, h1)
        )
        if r.random() < 0.30 * self.stage:
            span = max(2, margin // 2)
            edge = self.pick((slice(None, span), slice(-span, None)))
            ink[edge] = np.uint8(r.random(size=(span, w1)) > 0.75) * 255
        if r.random() < 0.86 * self.stage:
            ink = cv2.GaussianBlur(ink, (3, 3), r.uniform(0.39, 1.15))
        if r.random() < 0.73 * self.stage:
            threshold = r.uniform(66, 163)
            noise = r.normal(0, r.uniform(0, 30), size=(h1, w1))
            ink = np.uint8(ink + noise > threshold) * 255
        if r.random() < 0.21 * self.stage:
            ink = cv2.resize(
                cv2.resize(
                    ink,
                    (max(6, w1 * 3 // 4), max(9, h1 * 3 // 4)),
                    interpolation=cv2.INTER_AREA,
                ),
                (w1, h1),
            )
        if r.random() < 0.18 * self.stage:
            ink[r.random(size=(h1, w1)) < r.uniform(0.001, 0.014)] = self.pick((0, 255))
        image = patch(
            255 - ink, (0, 0, w1, h1), int(r.integers(17, 26)), r.uniform(0.91, 1.14)
        )
        if image is None:
            return None
        return image, expected

    def batch(self, n):
        data = np.zeros((n, 1, HEIGHT, WIDTH), np.float32)
        labels = np.zeros((n, 16), np.int64)
        strings = []
        for i in range(n):
            for _ in range(40):
                value = self.render()
                if value is not None:
                    break
            else:
                raise RuntimeError("Не удалось напечатать образец")
            image, truth = value
            h, w = image.shape
            y = (HEIGHT - h) // 2 + self.pick([-1, 0, 1])
            x = self.pick([4, 5, 6])
            data[i, 0, y : y + h, x : x + w] = image
            labels[i, : len(truth)] = [1 + CHARS.index(s) for s in truth]
            strings.append(truth)
        return (
            torch.from_numpy(data),
            torch.from_numpy(labels),
            torch.tensor(list(map(len, strings))),
            strings,
        )


@torch.inference_mode()
def measure(net, held, fine=False):
    net.eval()
    exact = hit = wrong = cases = 0
    for x, _, _, truth in held:
        for expected, (text, score) in zip(truth, decode(net(x).numpy()), strict=True):
            if (
                fine
                and text
                and not re.fullmatch(r"(?:ИТОГО?|[=+-]?[0-9]+[.,][0-9]{2})", text)
            ):
                text = "#"
            cases += 1
            exact += text == expected
            if score >= 0.88 and text not in ("", "#"):
                hit += text == expected
                wrong += text != expected
    return {"cases": cases, "exact": exact, "hit": hit, "wrong": wrong}


def fit(
    output,
    report,
    steps=5000,
    batch=36,
    seed=604721,
    rate=0.0025,
    warmup=True,
    fine=False,
    teacher=None,
):
    if teacher is not None and (not fine or steps != 3600 or teacher == output):
        raise ValueError(
            "Для промежуточной модели нужен отдельный файл и --fine --steps 3600"
        )
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = (FineReader() if fine else Reader()).to(memory_format=torch.channels_last)
    train = Data(seed)
    train.dense = fine
    dev = Data(seed + 1, True)
    held = [dev.batch(40) for _ in range(24)]
    opt = optimizer("shira", net.parameters(), rate)
    loss = nn.CTCLoss(blank=0, zero_infinity=True, reduction="none")
    lengths = torch.full((batch,), WIDTH // 4, dtype=torch.long)
    log = {
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "lr": rate,
        "optimizer": "ShiraStep",
        "alphabet": CHARS,
        "parameters": sum(p.numel() for p in net.parameters()),
        "fonts": {name: sha(ROOT / name) for name in (*FACES, *HELD)},
        "held_fonts": HELD,
        "warmup": warmup,
        "fine": fine,
        "epochs": [],
    }
    start = time.monotonic()
    best = float("-inf")
    for i in range(steps + 1):
        if i:
            net.train()
            if warmup:
                # Сначала связная последовательность, затем смаз и ловушки.
                train.stage = min(1.0, max(0.0, (i - 330) / 1050))
            x, y, sizes, _ = train.batch(batch)
            for group in opt.param_groups:
                group["lr"] = (
                    rate
                    * min(1.0, i / 70)
                    * (0.08 + 0.92 * 0.5 * (1 + math.cos(math.pi * i / steps)))
                )
            terms = loss(net(x).log_softmax(-1).transpose(0, 1), y, lengths, sizes)
            err = (terms / sizes.clamp_min(4 if warmup else 1)).mean()
            opt.zero_grad(set_to_none=True)
            err.backward()
            opt.step()
        if i in (0, 100, steps) or i % 250 == 0:
            row = dict(step=i, **measure(net, held, fine))
            if i:
                row["loss"] = round(float(err.detach()), 6)
            print(row, round(time.monotonic() - start, 1), flush=True)
            log["epochs"].append(row)
            quality = row["hit"] - row["wrong"] * 5
            if quality > best and i:
                best = quality
                log["selected"] = i
                log["parity"] = export(net, output, held[0][0][:8])
                log["sha256"] = sha(output)
            if i == 1000 and teacher is not None:
                if log["selected"] != 1000:
                    raise ValueError("Не воспроизведён промежуточный шаг")
                # Используем уже выполненный экспорт. Повторная трассировка
                # могла бы сдвинуть генераторы случайных чисел.
                teacher.write_bytes(output.read_bytes())
            report.write_text(
                json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--cold", action="store_true")
    p.add_argument("--fine", action="store_true")
    p.add_argument("--teacher", type=Path, help="Сохранить модель после шага 1000")
    a = p.parse_args()
    fit(a.output, a.report, a.steps, warmup=not a.cold, fine=a.fine, teacher=a.teacher)
