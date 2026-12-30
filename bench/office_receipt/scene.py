"""Генератор заданий, независимый от разметки городской кассовой выборки."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from integrations.office.receipt_words import LABELS
from scripts.angled_ocr import capture

FONTS = (
    "liberation/LiberationSans-Regular.ttf",
    "liberation/LiberationSerif-Bold.ttf",
    "open-sans/OpenSans-Regular.ttf",
    "dejavu/DejaVuSans.ttf",
    "dejavu/DejaVuSansMono.ttf",
)
HELD = (
    "noto/NotoSerif-Bold.ttf",
    "noto/NotoSans-Regular.ttf",
    "open-sans/OpenSans-Semibold.ttf",
    "dejavu/DejaVuSansCondensed.ttf",
)
if os.name == "nt":
    FONTS = ("segoeui.ttf", "arial.ttf")
    HELD = ("seguisb.ttf", "calibrib.ttf", "times.ttf", "verdana.ttf")


@lru_cache(maxsize=80)
def font(face, size):
    if os.name == "nt":
        return ImageFont.truetype(
            str(Path(os.environ["WINDIR"]) / "Fonts" / face), size
        )
    return ImageFont.truetype(str(Path("/usr/share/fonts/truetype") / face), size)


@dataclass
class Case:
    pixels: np.ndarray
    query: str
    amount: int | None
    unit: str
    mode: str
    box: tuple[int, int, int, int] | None


def bill(
    seed, *, photo=False, fresh=False, size=(1280, 720), force="", label="", value=None
):
    rng = random.Random(seed)
    w, h = size
    mode = force or rng.choice(
        ("regular",) * 7
        + ("duplicate", "two_amounts", "absent", "malformed", "small_change", "suffix")
    )
    face = rng.choice(HELD if fresh else FONTS)
    title = font(face, 29)
    normal = font(face, rng.randrange(19, 27))
    selected = font(face, rng.randrange(23, 34))
    displayed = label or rng.choice(LABELS[1:])
    amount = rng.randint(10015, 8_999_997) if value is None else value
    if amount > 0 and value is None and rng.random() < 0.2:
        amount = -amount
    sep = rng.choice([".", ",", ",", ","])
    grouping = rng.choice(["", " ", "", " "])
    unit = (
        rng.choice(["", "", "", "₽", "руб."])
        if "dejavu" in face or "noto" in face or face in ("segoeui.ttf", "seguisb.ttf")
        else rng.choice(["", "", "руб."])
    )
    if value is not None:
        unit = "₽" if "dejavu" in face else "руб."

    def fmt(n):
        raw = f"{abs(n) // 100:,}".replace(",", grouping) + sep + f"{abs(n) % 100:02d}"
        return ("-" if n < 0 else "") + raw + (" " + unit if unit else "")

    row = rng.randrange(1, 8)
    labels = rng.sample(
        [
            s
            for s in (
                *LABELS[1:],
                "Доставка",
                "Аванс",
                "Комиссия",
                "Перевод",
                "Наценка",
            )
            if s != displayed
        ],
        9,
    )
    labels[row] = displayed
    if mode == "absent":
        labels[row] = displayed + " за март"
    elif mode == "suffix":
        labels[row] = "Общий " + displayed.lower()
    nums = [rng.randint(122, 8_800_000) for _ in labels]
    nums[row] = amount
    other = (row + 4) % len(labels)
    if mode == "duplicate":
        labels[other] = displayed
    nums[other] = amount + 1 if mode == "small_change" else amount
    dark = rng.random() < 0.18
    base = "#1a2735" if dark else rng.choice(["#fffefa", "#f5faff", "#ffffff"])
    ink = "#f1f8ff" if dark else rng.choice(["#151515", "#1f2b35", "#123976"])
    soft = "#5c7080" if dark else "#a4b4c4"
    bgcolor = rng.choice(["#cedde8", "#f7f9fb", "#cfd6d1", "#172833"])
    image = Image.new("RGB", size, bgcolor)
    draw = ImageDraw.Draw(image)
    x = rng.randint(40, 200)
    end = w - rng.randint(45, 180)
    side = rng.randint(30, 65)
    draw.rounded_rectangle((x, 27, end, h - 25), radius=11, fill=base)
    draw.text(
        (x + side, 70),
        rng.choice(
            [
                "Сверка за март",
                "Индивидуальный счёт",
                "Кассовый чек",
                "Финансовый отчёт",
            ]
        ),
        font=title,
        anchor="lm",
        fill=ink,
    )
    first = rng.randint(145, 186)
    step = rng.randint(47, 55)
    draw.line((x + side, 108, end - side, 108), fill=soft, width=1)
    box = None
    for k, (tag, n) in enumerate(zip(labels, nums, strict=True)):
        y = first + step * k
        f = selected if k == row or mode == "duplicate" and k == other else normal
        text = fmt(n)
        if mode == "malformed" and k == row:
            text = text.replace(sep, 2 * sep)
        if rng.random() < 0.35:
            tag = tag.upper()
        if rng.random() < 0.45:
            tag += ":"
        draw.text((x + side, y), tag, font=f, fill=ink, anchor="lm")
        draw.text((end - side, y), text, font=f, fill=ink, anchor="rm")
        if mode == "two_amounts" and k == row:
            # Только отчётливо разделённые значения. Никакого наложения
            # помехи на ценность или подпись, даже на крупном шрифте.
            left = x + side + draw.textlength(tag, font=f)
            right = end - side - draw.textlength(text, font=f)
            extra = fmt(100)
            if right - left < draw.textlength(extra, font=f) + 90:
                extra = "1,00"
            if right - left - draw.textlength(extra, font=f) < 32:
                raise ValueError("Нет места для второго числа")
            draw.text(
                (round((left + right) * 0.50), y), extra, font=f, fill=ink, anchor="mm"
            )
        if k == row:
            box = draw.textbbox((end - side, y), text, font=f, anchor="rm")
    image = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    if photo:
        image, quad = capture(image, seed + 999, near=True)
        warp = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]),
            np.float32(quad * image.shape[1::-1]),
        )
        a, b, c, d = box
        points = cv2.perspectiveTransform(
            np.float32([[[a, b], [c, b], [c, d], [a, d]]]), warp
        )[0]
        box = (*points.min(0), *points.max(0))
    expected = amount if mode in ("regular", "small_change") else None
    return Case(
        image, displayed, expected, unit, mode, box if expected is not None else None
    )
