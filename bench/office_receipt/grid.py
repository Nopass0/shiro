"""Разные реестры с похожими номерами. Вход зрения — только изображение."""

from __future__ import annotations

import random
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .scene import FONTS, HELD, capture, font


@dataclass
class Table:
    pixels: np.ndarray
    label: str
    key: str
    amount: int | None
    unit: str
    mode: str
    box: tuple[float, float, float, float] | None
    photo: bool
    font: str
    size: int


DEV = (
    "Сумма",
    "К оплате",
    "Доход",
    "Остаток",
    "Поступило",
    "Расход",
    "Долг",
    "Оплачено",
    "Скидка",
)
UNSEEN = (
    "Надбавка",
    "Резерв",
    "Выплата",
    "Получено",
    "Комиссия",
    "Подписка",
    "Хранение",
    "Доставка",
    "Перевод",
)
NEGATIVE = (
    "key_absent",
    "key_twice",
    "key_prefix",
    "label_twice",
    "label_suffix",
    "missing",
    "malformed",
    "subtotal",
    "split",
    "different_table",
    "code_suffix",
    "split_money",
    "foreign",
)
POSITIVE = (
    "regular",
    "reversed",
    "zero_first",
    "similar",
    "other_missing",
    "near_extra",
    "shadow",
    "short",
    "broad",
    "offset",
    "misleading",
)
NAMES = (
    "Липа",
    "Ясень",
    "Этюд",
    "Ручей",
    "Роза",
    "Бук",
    "Маяк",
    "Лес",
    "Лира",
    "Юла",
    "Опора",
    "Север",
    "Ива",
    "Риф",
    "Нота",
)


def money(n, sep, thousands, unit):
    grouped = f"{abs(n) // 100:,}".replace(",", thousands)
    return (
        ("-" if n < 0 else "")
        + grouped
        + sep
        + f"{abs(n) % 100:02d}"
        + (" " + unit if unit else "")
    )


def other_key(code, rng):
    i = rng.randrange(len(code))
    digit = str((int(code[i]) + rng.randint(1, 9)) % 10)
    return code[:i] + digit + code[i + 1 :]


def labels(rng, fresh, mode):
    count = rng.randint(2, 4)
    common = rng.choice((DEV, UNSEEN)) if fresh else DEV
    cols = rng.sample(common, count)
    title = cols[0]
    if mode == "label_twice":
        cols[1] = title
    if mode == "label_suffix":
        cols[0] = title + " с НДС"
    identity = rng.choice(["Номер", "Заявка", "Счёт", "Заказ", "Код", "Проект"])
    cols += [identity]
    if rng.randrange(2) or mode == "short":
        cols += ["Склад"]
    order = list(range(len(cols)))
    rng.shuffle(order)
    if mode == "reversed":
        j = order.index(count)
        order[j], order[-1] = order[-1], order[j]
    return title, cols, count, order


def records(rng, size, mode, ncols, id_col, fmt):
    key = "".join(str(rng.randrange(10)) for _ in range(rng.randint(4, 8)))
    if mode == "zero_first":
        key = "0" + key[1:]
    keys = []
    for _ in range(size):
        k = other_key(key, rng)
        while k in keys:
            k = other_key(key, rng)
        keys.append(k)
    row = rng.randrange(size)
    if mode == "different_table":
        row = size - 2
    if mode == "subtotal":
        row = size - 1
    if mode == "key_prefix":
        keys[row] = key + "0"
    elif mode == "code_suffix":
        keys[row] = key + "-В"
    elif mode != "key_absent":
        keys[row] = key
    if mode == "key_twice":
        keys[(row + 1) % size] = key
    if mode == "subtotal":
        keys[row] = "Итого"
    wanted = rng.randint(101, 7_999_999)
    if rng.randrange(3) == 0:
        wanted = -wanted
    data = []
    for i in range(size):
        cells = []
        for j in range(ncols):
            n = rng.randint(101, 7_999_999)
            if mode == "similar" or j == 0:
                n = wanted + rng.choice([-1, 1, -10, 10])
            if mode == "shadow" and j == 1:
                n = wanted
            if j == 0 and i == row:
                n = wanted
            if j == id_col:
                s = keys[i]
            elif j > id_col:
                s = NAMES[i]
            else:
                s = fmt(n)
            if i == row:
                if mode == "other_missing" and j == 1:
                    s = ""
                if mode == "missing" and j == 0:
                    s = ""
                if mode == "malformed" and j == 0:
                    s = "123,4"
                if mode == "split" and j == 0:
                    s = "3,50    4,50"
                if mode == "split_money" and j == 0:
                    s = fmt(350) + "         " + fmt(450)
                if mode == "misleading" and j == 1:
                    s = ""
                if mode == "foreign" and j == 0:
                    s = ""
                if mode == "foreign" and j == 1:
                    s = fmt(wanted)
            elif mode == "near_extra" and j == 1 and i % 2:
                s = ""
            cells.append(s)
        data.append(cells)
    return key, wanted, row, data


def page(seed, *, mode="", fresh=False, photo=False, override=None):
    rng = random.Random(seed)
    if not mode:
        mode = rng.choice(POSITIVE + POSITIVE + NEGATIVE)
    label, cols, id_col, order = labels(rng, fresh, mode)
    face = rng.choice(HELD if fresh else FONTS)
    size = rng.randint(17 if fresh else 19, 27)
    unit = (
        rng.choice(["₽", "€", "$", "₽"])
        if face.startswith(("dejavu", "noto", "seg", "verd"))
        else rng.choice(["руб.", "$", "€"])
    )
    sep = rng.choice([".", ",", ","])
    thousands = rng.choice(["", " ", ""])
    n = rng.randrange(4, 13)
    if mode == "short":
        n = 3

    def fmt(x):
        return money(x, sep, thousands, unit)

    key, wanted, row, data = records(rng, n, mode, len(cols), id_col, fmt)
    if override:
        label, key, wanted, unit = override
        cols[0] = label
        data[row][id_col] = key
        data[row][0] = money(wanted, ",", " ", unit)
    if mode == "different_table":
        data.insert(
            row - 1,
            [
                "Лимит" if j == 0 else "Другое" if j == id_col else "Тест"
                for j in range(len(cols))
            ],
        )
        n += 1
        row += 1
    mono = font(face, size)
    cap = font(face, size + rng.choice((-1, 0, 1, 2)))
    # Геометрию делает генератор. Сумма и номер не входят в признаки выбора.
    pad = rng.randint(17, 39)
    widths = [
        int(
            max([cap.getlength(t), *(mono.getlength(v[j]) for v in data)])
            + 2 * pad
            + rng.randint(0, 80)
        )
        for j, t in enumerate(cols)
    ]
    if mode in ("broad", "offset", "misleading", "foreign"):
        widths[0] += rng.randint(52, 177)
    pitch = rng.randint(round(size * 1.65), round(size * 2.4))
    y0 = rng.randint(63, 105)
    x0 = rng.randint(18, 74)
    w = max(900, sum(widths) + x0 + rng.randint(17, 87))
    h = y0 + (n + 1) * pitch + rng.randint(29, 97)
    if photo:
        w = max(w, 1280, round(h * 16 / 9))
        h = round(w * 9 / 16)
    bg, odd, fg, header, col, grid = rng.choice(
        [
            ("#ffffff", "#f7fafb", "#162332", "#e4f1f2", "#153642", "#c2cace"),
            ("#15222d", "#192432", "#ffffff", "#263a52", "#6cf5d0", "#334553"),
            ("#fffef5", "#fffdf2", "#423633", "#f5e9d9", "#653123", "#e6d9bb"),
            ("#ffffff", "#ffffff", "#101010", "#164879", "#ffffff", "#eeeeee"),
        ]
    )
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    head = rng.choice(
        (
            "Заявки на комплектование",
            "Лицевые счета",
            "Сверка отгрузок",
            "Касса",
            "Операции по складам",
            "Отправления",
        )
    )
    d.text((x0, y0 // 2), head, fill=fg, font=font(face, size + 6), anchor="lm")
    if mode == "subtotal":
        d.text((w - 28, y0 // 2), key, fill=fg, font=mono, anchor="rm")
    lines = rng.randrange(4)
    positions = [rng.choice(["l", "m", "r"]) for _ in widths]
    heads = [rng.choice(["l", "m", "r"]) for _ in widths]
    if mode in ("broad", "offset", "misleading", "foreign"):
        heads[0], positions[0] = (
            ("l", "r") if mode == "broad" or order.index(0) else ("r", "l")
        )
        if mode != "broad":
            side = 1 if heads[0] == "r" else -1
            positions[order[order.index(0) + side]] = heads[0]
    box = None
    for i, values in enumerate([cols, *data]):
        y = y0 + i * pitch
        d.rectangle(
            (x0, y, x0 + sum(widths), y + pitch),
            fill=header if not i else odd if i % 2 else bg,
        )
        if lines & 1:
            d.line((x0, y + pitch, x0 + sum(widths), y + pitch), fill=grid, width=1)
        x = x0
        for j in order:
            wi = widths[j]
            if lines & 2:
                d.line((x, y, x, y + pitch), fill=grid, width=1)
            align = heads[j] if not i else positions[j]
            start = x + {"l": pad, "m": wi // 2, "r": wi - pad}[align]
            xy = (start, y + pitch // 2 + rng.choice([0, 0, 0, -1, 1]))
            f = mono if i else cap
            d.text(xy, values[j], font=f, fill=fg if i else col, anchor=align + "m")
            if i == row + 1 and j == 0:
                box = d.textbbox(xy, values[j], font=f, anchor=align + "m")
            x += wi
    pixels = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    if photo:
        pixels, quad = capture(pixels, seed + 882942, near=True)
        warp = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]),
            np.float32(quad * pixels.shape[1::-1]),
        )
        a, b, c, d = box
        corners = cv2.perspectiveTransform(
            np.float32([[[a, b], [c, b], [c, d], [a, d]]]), warp
        )[0]
        box = (*corners.min(0), *corners.max(0))
    token = {"руб.": "₽"}.get(unit, unit)
    positive = mode in POSITIVE
    assert positive or mode in NEGATIVE
    return Table(
        pixels,
        label,
        key,
        wanted if positive else None,
        token,
        mode,
        box if positive else None,
        photo,
        face,
        size,
    )
