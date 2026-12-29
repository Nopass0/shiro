"""Render three separate views of the VPT action benchmark from the released reports."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def draw(folder, path):
    def load(name):
        return json.loads((folder / f"motion_{name}.json").read_bytes())

    exp = load("expansion")
    lag = load("v2_delays")["test"]["delay_ticks_f1_W_jump_turn_triple"]
    data = exp["paired"]["test"]["combined"]
    fit = exp["fit"]
    image = Image.new("RGB", (1560, 1040), "#edf2f6")
    g = ImageDraw.Draw(image)
    ink = "#142c43"
    mute = "#4c6579"
    white = "#ffffff"
    teal = "#087b70"
    line = "#dfe7ed"
    coral = "#bf5436"

    def t(x, y, s, size=23, color=ink, bold=False, anchor="lt"):
        f = ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)
        g.text((x, y), s, color, font=f, anchor=anchor)

    def decimal(n, d=3):
        return f"{n:.{d}f}".replace(".", ",")

    g.rectangle((0, 0, 1560, 191), fill=ink)
    t(51, 32, "ШИ́РО   /   ДВИЖЕНИЕ ПО КАДРАМ   /   VPT", 20, "#8fe7d7", True)
    t(51, 76, "Вперёд, прыжок и поворот в одном такте", 47, white, True)
    t(
        51,
        146,
        "407 записей для обучения     •     40 для настройки     •     22 для теста     •     103 903 параметра",
        24,
        "#d4deea",
    )

    g.rounded_rectangle((38, 219, 748, 664), 28, white)
    t(70, 254, "Как менялась точность", 32, ink, True)
    t(70, 306, "F1 тройного действия в проверочных окнах", 22, mute)
    for q in [0.0, 0.1, 0.2, 0.3, 0.4]:
        y = 576 - round(q * 535)
        g.line((136, y, 694, y), line, 2)
        t(119, y, decimal(q, 1), 19, mute, anchor="rm")
    pts = [
        (136 + round(558 * r["epoch"] / 24), 576 - round(r["triple"] * 535))
        for r in fit["learning_curve"]
    ]
    g.line(pts, teal, 6, joint="curve")
    for i, (x, y) in enumerate(pts):
        if i % 4 == 0:
            t(x, 594, str(i), 19, mute, anchor="mt")
        if i == fit["best"]:
            g.ellipse((x - 9, y - 9, x + 9, y + 9), fill=coral)
        else:
            g.ellipse((x - 4, y - 4, x + 4, y + 4), fill=teal)
    t(70, 627, f"Выбрана эпоха {fit['best']} из 24 по сводной метрике", 20, coral, True)

    g.rounded_rectangle((778, 219, 1522, 664), 28, white)
    t(812, 254, "Проверка на 114 813 кадрах", 32, ink, True)
    t(812, 307, "Действие", 21, mute)
    t(1317, 307, "Было", 21, mute, anchor="rt")
    t(1484, 307, "Стало", 21, mute, anchor="rt")
    for i, (key, name) in enumerate(
        [
            ("w", "Вперёд"),
            ("jump", "Прыжок"),
            ("yaw", "Поворот"),
            ("double", "Вперёд и поворот"),
            ("triple", "Все три одновременно"),
        ]
    ):
        y = 344 + i * 47
        g.line((812, y - 7, 1484, y - 7), line, 1)
        t(812, y + 4, name, 23, ink, i == 4)
        t(1317, y + 4, decimal(data["before"][key]), 23, mute, anchor="rt")
        t(1484, y + 4, decimal(data["after"][key]), 23, teal, True, "rt")
    t(812, 595, "F1 для тех же кадров и той же стороны поворота.", 21, mute)
    t(812, 629, "95% интервал прироста от −0,007 до +0,018.", 21, coral)
    g.rounded_rectangle((38, 690, 1522, 966), 28, white)
    t(71, 725, "Почему важен момент нажатия", 31, ink, True)
    t(71, 787, "Наиболее похожее действие появляется", 22, mute)
    t(71, 824, "на один такт позже человеческого.", 22, mute)
    t(71, 889, "Один такт в записи равен 50 мс.", 23, teal, True)
    for i, k in enumerate(range(-3, 5)):
        x = 753 + i * 97
        v = lag[str(k)][-1]
        y = 895 - round(207 * v)
        fill = teal if k == 0 else (coral if k == 1 else "#90a8bc")
        g.rounded_rectangle((x - 31, y, x + 31, 895), 7, fill)
        t(x, y - 14, decimal(v), 19, ink, True, "mb")
        t(x, 913, "0" if k == 0 else f"{k:+d}", 20, mute, False, "mt")
    t(
        46,
        993,
        "Это сравнение с действиями людей в записи. Измерение не учитывает захват кадра, управление игрой и отрисовку.",
        21,
        mute,
    )
    image.save(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--folder", type=Path, default=Path("reports"))
    args = p.parse_args()
    draw(args.folder, args.out)
