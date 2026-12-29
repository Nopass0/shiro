"""Полный клиентский кадр Calc, его координаты и проверенные действия."""

from __future__ import annotations

import cv2
from PIL import Image, ImageDraw

from bench.office_calc_movie import CORAL, INK, LIGHT, NAMES, SEA, H, W, describe, font

MUTED = "#465F75"


def paragraph(draw, text, xy, width, size, *, color=INK, bold=False):
    left, top = xy
    face = font(size, bold)
    line = ""
    for word in text.split():
        trial = (line + " " + word).strip()
        if draw.textlength(trial, font=face) > width:
            if not line:
                raise ValueError("Слово не помещается в подпись.")
            draw.text((left, top), line, fill=color, font=face)
            top += size + 9
            line = word
        else:
            line = trial
    draw.text((left, top), line, fill=color, font=face)
    return top + size + 9


def draw_native(result, frame, i, series, total, *, reopened=None):
    bgr, cmd, edit = frame
    if bgr.shape != (697, 1024, 3):
        raise ValueError("Изменился размер клиентской области.")
    image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    label, message, color, hold = describe(result, result["commands"], i, edit)
    title = NAMES[result["mode"]]
    if reopened:
        a, b, c = reopened
        label = "Открываю заново"
        message = f"Снова вижу {a} заказов. Объём — {b}. Сумма — {c} ₽. Перенесу итоги в ответ."
        color, hold = SEA, 34
    elif cmd["action"] == "click":
        label = "Щелчок мышью" if color != CORAL else "Исправление"
    elif cmd["action"] == "type":
        if cmd["typed"] == cmd["value"]:
            label = "Ввод и Enter"
            message = (
                f"Рамка на месте. Ввожу {cmd['typed']} и сверяю число с новым снимком."
            )
        else:
            label = "Опечатка"
            message = f"Ши́ро выбрала число {cmd['value']}. Стенд заменяет последнюю цифру и вводит {cmd['typed']}."
    elif cmd["action"] == "stop":
        label = "Сверка файла"
    canvas = Image.new("RGB", (W, H), LIGHT)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 75), fill=INK)
    draw.text(
        (32, 14),
        f"ШИ́РО    /    CALC      {series:02}   ·   {title}",
        fill="white",
        font=font(29, True),
    )
    step = (
        f"Кадр {i + 1} из {len(result['commands'])}"
        if not reopened
        else "Повторное открытие"
    )
    draw.text(
        (W - 32, 20),
        "Windows Server 2025    /    " + step,
        anchor="ra",
        fill="#A6E7DD",
        font=font(22),
    )
    x0, y0 = 30, 100
    draw.rectangle((x0 - 1, y0 - 1, x0 + 1024, y0 + 697), fill="#92A9BC")
    canvas.paste(image, (x0, y0))
    panel = 1083
    draw.rectangle((panel, 100, W - 30, 796), fill="white")
    left, width = panel + 20, W - panel - 70
    draw.text((left, 120), "Проверить итоги", fill=INK, font=font(25, True))
    for k, name in enumerate(result["requested"]):
        y = 178 + k * 45
        active = cmd.get("header") == name
        draw.ellipse(
            (left, y + 11, left + 10, y + 21), fill=color if active else "#A9BEC9"
        )
        draw.text(
            (left + 24, y), name, fill=color if active else MUTED, font=font(23, active)
        )
    draw.line((left, 339, left + width, 339), fill="#C3D1DC", width=2)
    end = paragraph(draw, label, (left, 366), width, 29, color=color, bold=True)
    end = paragraph(draw, message, (left, end + 20), width, 22)
    if end > 676:
        raise ValueError("Подпись вышла за отведённую область.")
    if cmd.get("rect"):
        l, t, r, b = cmd["rect"]
        if cmd["action"] in ("click", "refocus"):
            x, y = x0 + cmd["x"], y0 + cmd["y"]
            draw.rectangle(
                (x0 + l - 2, y0 + t - 2, x0 + r + 1, y0 + b + 1), outline=color, width=2
            )
            for radius, stroke, thickness in [
                (12, INK, 5),
                (11, "white", 4),
                (10, color, 3),
                (3, color, 3),
            ]:
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius),
                    outline=stroke,
                    width=thickness,
                )
            sub = f"Точка ({cmd['x']}, {cmd['y']})"
        else:
            sub = "Фокус подтверждён"
    elif cmd["action"] == "stop":
        sub = f"Совпало ячеек — {result['saved_cells']}"
    elif cmd["action"] == "cancel":
        sub = "Нажимаю Escape"
    else:
        sub = "Файл без изменений"
    draw.text((left, 706), sub, fill=color, font=font(20, True))
    if reopened:
        detail = "Итоги совпали"
    else:
        detail = f"Решение за {result['decision_ms'][i]:.1f} мс".replace(".", ",")
    draw.text((left, 746), detail, fill=MUTED, font=font(19))
    draw.rectangle((0, 824, W, H), fill=INK)
    draw.text(
        (32, 844),
        "Повтор по снимкам окна  ·  Темп замедлен, метки щелчков добавлены. Время решения без снимка и ввода.",
        fill="white",
        font=font(20),
    )
    return canvas, hold
