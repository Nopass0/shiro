"""Charts from aggregate action counts. No player images or identity data."""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1600, 980
BG = "#101924"
TEXT = "#f2f6fa"
SOFT = "#a9bfd0"
MUTED = "#83a1ba"
BARS = "#2b4053"
METHODS = [
    ("repeat", "Повтор кадра", "#ff9976"),
    ("hold", "Повтор действий", "#bb9aff"),
    ("straight", "Только клавиши", "#78bbff"),
    ("guarded", "Клавиши с прогнозом", "#49d9bc"),
]
RATES = ("10", "5", "mixed")
LABELS = ("10 кадров/с", "5 кадров/с", "Переменная частота")


@lru_cache(maxsize=20)
def face(size, bold):
    name = "NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf"
    return ImageFont.truetype("assets/fonts/" + name, size)


def plot(report, which, folder):
    joint = which == "joint"
    target = folder / ("318-motion-cadence.png" if joint else "319-motion-idle.png")
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)

    def label(x, y, s, n, color=TEXT, bold=False, anchor="lm"):
        f = face(n, bold)
        b = draw.textbbox((x, y), s, font=f, anchor=anchor)
        if b[0] < 0 or b[2] > WIDTH or b[1] < 0 or b[3] > HEIGHT:
            raise ValueError(s)
        draw.text((x, y), s, font=f, anchor=anchor, fill=color)

    label(
        70,
        55,
        "ШИ́РО     /     ДВИЖЕНИЕ     /     " + ("01" if joint else "02") + "   ИЗ   02",
        23,
        SOFT,
        True,
    )
    title = (
        "Вперёд, прыжок и поворот одновременно"
        if joint
        else "Как часто Ши́ро двигается, когда человек стоит"
    )
    label(70, 125, title, 50, TEXT, True)
    subtitle = (
        "F1 совпадения трёх команд в одном такте. Больше — лучше."
        if joint
        else "Доля ложных движений среди тактов покоя. Меньше — лучше."
    )
    label(70, 191, subtitle, 28, SOFT)
    for x, (_, s, col) in zip((70, 391, 802, 1160), METHODS, strict=True):
        draw.ellipse((x, 243, x + 18, 261), fill=col)
        label(x + 30, 251, s, 25, col, True)
    m = report["rates"]

    def value(rate, method):
        result = m[rate]["metrics"][method]
        return result["triple"][0] if joint else result["idle_rate"]

    maximum = max(value(r, method) for r in RATES for method, _, _ in METHODS)
    for i, (rate, name) in enumerate(zip(RATES, LABELS, strict=True)):
        y = 318 + i * 172
        draw.line((70, y - 30, 1530, y - 30), fill=BARS, width=2)
        label(70, y + 45, name, 27, TEXT, True)
        hz = m[rate]["mean_observation_hz"]
        label(70, y + 86, f"{hz:.2f} из 20 тактов".replace(".", ","), 22, MUTED)
        for j, (method, _, color) in enumerate(METHODS):
            score = value(rate, method)
            py = y + j * 34
            end = 480 + int(895 * score / maximum)
            draw.rectangle((480, py - 9, 1375, py + 9), fill="#1d2b3a")
            if score > 0:
                draw.rectangle((480, py - 9, end, py + 9), fill=color)
            s = (f"{score:.3f}" if joint else f"{score * 100:.1f} %").replace(".", ",")
            label(1525, py - 1, s, 24, color, True, "rm")
    draw.line((70, 804, 1530, 804), fill=BARS, width=2)
    if joint:
        explanation = "Засчитаны верное направление поворота от 0,75°, нажатые «вперёд» и «прыжок»."
    else:
        explanation = "Покой по меткам VPT означает, что нет ни «вперёд», ни прыжка, ни поворота от 0,75°."
    label(70, 843, explanation, 24, TEXT)
    label(
        70,
        893,
        "6 записей VPT  ·  159 отрезков по 8 с  ·  25 440 тактов в каждом режиме  ·  Timing на JVM",
        23,
        SOFT,
    )
    label(
        70,
        936,
        "Проверка предложенных команд по видео. События в игре от действий модели не менялись.",
        22,
        MUTED,
    )
    with target.open("xb") as f:
        image.save(f, "PNG")
    return target


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("out", type=Path)
    target = arg.parse_args().out
    d = json.loads(Path("reports/motion-cadence-test.json").read_bytes())
    lock = (
        Path("reports/motion-cadence-freeze.json").read_bytes().replace(b"\r\n", b"\n")
    )
    if d["protocol_sha256"] != hashlib.sha256(lock).hexdigest() or d["ticks"] != 25440:
        raise ValueError("wrong study")
    for key in ("joint", "idle"):
        print(plot(d, key, target))


if __name__ == "__main__":
    main()
