"""Produce a Russian engineering figure from paired room replay logs."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BG = "#F2F5F8"
INK = "#132C41"
LIGHT = "#516578"
RED = "#C55244"
TEAL = "#087A71"
WHITE = "#FFFFFF"
LINE = "#E6ECF0"


def draw(old, new, out, part):
    a, b = [json.loads(p.read_bytes()) for p in (old, new)]
    fig = Image.new("RGB", (1480, 925), BG)
    g = ImageDraw.Draw(fig)

    def text(x, y, body, size, color=INK, bold=False, anchor="la"):
        name = "DejaVuSans" + ("-Bold" if bold else "") + ".ttf"
        font = ImageFont.truetype(name, size)
        g.text((x, y), body, fill=color, font=font, anchor=anchor)

    g.rectangle((0, 0, 1480, 166), fill=INK)
    text(
        50,
        26,
        "ШИ́РО     /     ГОЛОСОВОЙ КАНАЛ     /     " + part.upper(),
        19,
        "#96E6D5",
        True,
    )
    text(50, 69, "Что происходит, когда ты перебиваешь Ши́ро", 46, WHITE, True)
    text(
        50,
        129,
        "Русские команды в записи  •  Голос Ши́ро синтезирован в Windows  •  Комната смоделирована",
        23,
        "#C4D5E4",
    )
    n = b["room"]["examples"]

    def panel(x, title, desc, metric):
        width = 675
        g.rounded_rectangle((x, 190, x + width, 722), radius=26, fill=WHITE)
        text(x + 28, 214, title, 28, INK, True)
        text(x + 28, 259, desc, 20, LIGHT)
        rows = [
            ("single", "Один путь звука"),
            ("room", "Прямой звук и два отражения"),
            ("drift", "Отражения и дрейф частоты"),
        ]
        for i, (key, caption) in enumerate(rows):
            y = 310 + i * 132
            assert a[key]["examples"] == b[key]["examples"] == n
            assert a[key]["controls"] == b[key]["controls"] == n
            assert [(z["clip"], z["voice"], z["expected"]) for z in a[key]["rows"]] == [
                (z["clip"], z["voice"], z["expected"]) for z in b[key]["rows"]
            ]
            text(x + 26, y, caption, 21, INK, True)
            for j, (name, table, c) in enumerate(
                [("Раньше", a, RED), ("Сейчас", b, TEAL)]
            ):
                pos = y + 40 + j * 38
                count = table[key][metric]
                text(x + 26, pos, name, 19, LIGHT)
                start = x + 136
                length = 401
                g.rounded_rectangle(
                    (start, pos + 3, start + length, pos + 21), radius=7, fill=LINE
                )
                if count > 0:
                    g.rounded_rectangle(
                        (start, pos + 3, start + round(length * count / n), pos + 21),
                        radius=7,
                        fill=c,
                    )
                text(x + 646, pos + 11, f"{count} / {n}", 20, c, True, "rm")

    panel(50, "Ложные перебивания", "Только голос Ши́ро. Меньше лучше.", "echo_triggers")
    panel(
        755,
        "Точно распознанные слова",
        "Человек говорит поверх Ши́ро. Больше лучше.",
        "exact",
    )
    r = b["room"]
    g.rounded_rectangle((50, 741, 1430, 870), radius=25, fill="#D9EDE9")
    text(73, 759, "При двух отражениях", 25, TEAL, True)
    text(
        73,
        804,
        f"Ши́ро вовремя заметила {r['observed']} обращений из {n}. Медиана задержки составила {r['delay'][0]:.0f} мс.",
        24,
        INK,
    )
    text(
        73,
        839,
        "Задержка измерена от начала слова до обнаружения речи, без ожидания окончательной расшифровки.",
        19,
        LIGHT,
    )
    text(
        51,
        887,
        "В каждом режиме повторяются те же записи. Физические микрофон и колонки в тесте не использовались.",
        19,
        LIGHT,
    )
    fig.save(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--part", default="Настройка")
    draw(**vars(p.parse_args()))
