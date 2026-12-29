"""Plot measured differences for each held-out movement episode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def plot(report, output):
    data = json.loads(report.read_text())
    ref, net = data["baseline"], data["primary"]
    fontdir = Path("/usr/share/fonts/truetype/dejavu")
    canvas = Image.new("RGB", (1500, 942), "#0E1621")
    draw = ImageDraw.Draw(canvas)
    white, grey, mint, red, blue, sky = (
        "#F4F6F9",
        "#ACC0D0",
        "#62DEC0",
        "#F5A881",
        "#1C2B3D",
        "#87B8FF",
    )

    def text(x, y, title, n=20, colour=white, b=False, anchor="la"):
        f = fontdir / ("DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf")
        draw.text(
            (x, y),
            title,
            fill=colour,
            font=ImageFont.truetype(str(f), n),
            anchor=anchor,
        )

    def number(x, n=3):
        return f"{x:.{n}f}".replace(".", ",")

    text(54, 35, "ШИ́РО    /    МОТОРНАЯ СЕТЬ", 20, sky, True)
    text(
        1445,
        35,
        "22 НОВЫХ ЭПИЗОДА     ·     99 700 КАДРОВ     ·     20 ГЦ",
        19,
        grey,
        True,
        "ra",
    )
    text(52, 83, "Реже двигается в покое, точнее совмещает действия", 42, white, True)
    text(
        54,
        151,
        "Записи людей из VPT. Каждое действие предсказано по текущему и предыдущим кадрам.",
        23,
        grey,
    )
    for i, (k, title) in enumerate(
        [
            ("idle", "Лишние действия в покое"),
            ("triple", "Вперёд, прыжок и поворот"),
            ("rising_avg", "Точный момент начала"),
        ]
    ):
        x = 54 + i * 473
        draw.rounded_rectangle((x, 212, x + 446, 398), 20, fill=blue)
        text(x + 21, 232, title, 23, white, True)
        if k == "idle":
            a, b = (number(z[k] * 100, 2) + "%" for z in (ref, net))
            detail = "6 124 → 4 769 из 40 175 тактов"
        elif k == "triple":
            a, b = (number(z[k], 4) for z in (ref, net))
            detail = "F1 по всем тактам с учётом стороны"
        else:
            a, b = (number(z[k][0], 4) for z in (ref, net))
            detail = "Среднее F1 по четырём событиям"
        text(x + 20, 293, a, 33, grey, True)
        text(x + 193, 290, "→", 34, grey)
        text(x + 241, 293, b, 33, mint, True)
        text(x + 20, 355, detail, 19, grey)
    a = ref["episodes"]
    b = net["episodes"]
    diff = np.array([b[k]["triple"] - a[k]["triple"] for k in a])
    text(55, 449, "Изменение F1 тройного действия в каждом эпизоде", 27, white, True)
    text(
        1445,
        454,
        f"Улучшение в {int((diff > 0).sum())} из {len(diff)} эпизодов",
        21,
        mint,
        True,
        "ra",
    )
    bound = np.ceil(max(abs(diff)) / 0.02) * 0.02
    half = 125
    y0 = 640
    for sign in (1, 0, -1):
        y = y0 - sign * half
        draw.line(
            (145, y, 1444, y), fill="#7993AA" if sign == 0 else "#273C51", width=2
        )
        text(
            130,
            y,
            ("+" if sign > 0 else "") + number(sign * bound, 2),
            19,
            grey,
            anchor="rm",
        )
    for i, v in enumerate(diff):
        x = 157 + i * 59
        y = y0 - round(half * v / bound)
        if y != y0:
            draw.rectangle(
                (x, min(y, y0), x + 35, max(y, y0)), fill=mint if v > 0 else red
            )
        text(x + 18, 782, str(i + 1).zfill(2), 18, grey, anchor="ma")
    lo, _, hi = net["intervals"]["triple_episode_mean"]
    text(
        55,
        834,
        "Парная перевыборка эпизодов, 10 000 повторов. 95% интервал для среднего изменения F1",
        22,
        grey,
    )
    text(1440, 834, f"+{number(lo, 4)} … +{number(hi, 4)}", 22, mint, True, "ra")
    text(
        55,
        885,
        "Здесь измерено совпадение с записями игроков. Успешность автономной игры требует отдельной проверки.",
        20,
        grey,
    )
    canvas.save(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument(
        "--report", type=Path, default=Path("reports/motion_reaction_test.json")
    )
    a = p.parse_args()
    plot(a.report, a.output)
