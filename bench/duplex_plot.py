"""Draw the measured Windows interruption intervals. No estimated audio times."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def draw(report, out):
    rows = [r for r in report["replay"] if r["device_ms"] == 50 and r["id"] is not None]
    ink = "#132c41"
    green = "#006f61"
    mute = "#4e657b"
    orange = "#cc6033"
    white = "#ffffff"
    light = "#e5ebef"
    f = Image.new("RGB", (1520, 1050), "#f1f5f7")
    g = ImageDraw.Draw(f)

    def t(x, y, body, size=23, c=ink, b=False, a="lt"):
        font = ImageFont.truetype("DejaVuSans" + ("-Bold" if b else "") + ".ttf", size)
        g.text((x, y), body, fill=c, font=font, anchor=a)

    g.rectangle((0, 0, 1520, 184), ink)
    t(
        53,
        31,
        "ШИ́РО    /    WINDOWS SERVER 2025    /    50 МС НА БЛОК",
        20,
        "#88e2cc",
        True,
    )
    t(53, 75, "Как быстро Ши́ро уступает слово", 50, white, True)
    t(
        53,
        143,
        "Отсчёт с начала слова человека. Слева — выход клиента, справа — событие распознавателя.",
        23,
        "#ccdae5",
    )
    g.rounded_rectangle((38, 211, 1482, 866), 26, white)
    t(68, 242, "Команда", 23, ink, True)
    t(305, 242, "Ши́ро замолчала", 23, green, True)
    t(640, 242, "Команда распознана", 23, orange, True)
    t(1445, 242, "Время, мс", 21, mute, False, "rt")
    elapsed = [
        r[k] or 0 for r in rows for k in ("quiet_output_ms", "word_after_onset_ms")
    ]
    upper = max(1200, 200 * int((max(elapsed, default=0) + 275) // 200))
    scale = 1150 / upper
    for ms in range(0, upper + 1, 200 if upper <= 1600 else 400):
        x = 257 + int(ms * scale)
        g.line((x, 322, x, 828), light, 2)
        t(x, 290, f"{ms:,}".replace(",", " "), 19, mute, False, "mt")
    for n, r in enumerate(rows):
        y = 348 + 51 * n
        label = r["expected"].replace("вперед", "вперёд")
        if label == "стой":
            label += "  " + str(n + 1)
        t(68, y, label, 23, ink, False, "lm")
        q = r["quiet_output_ms"]
        w = r["word_after_onset_ms"]
        if q is not None and q >= 0:
            x1 = max(259, 257 + round(q * scale))
            g.rounded_rectangle((258, y - 6, x1, y + 6), 6, green)
            t(x1 + 12, y, f"{q:.0f}", 20, green, True, "lm")
        else:
            t(
                259,
                y,
                "Слишком рано" if q is not None else "Нет реакции",
                18,
                orange,
                True,
                "lm",
            )
        if w is not None:
            x2 = 257 + round(w * scale)
            g.ellipse((x2 - 8, y - 8, x2 + 8, y + 8), fill=orange)
            t(x2 + 13, y, f"{w:.0f}", 19, orange, True, "lm")
    g.rounded_rectangle((38, 887, 1482, 992), 22, "#d7ede8")
    stat = report["current"]["device50"]

    def num(x):
        return "—" if x is None else f"{x:.0f}"

    t(
        70,
        911,
        f"До тишины     •     медиана {num(stat['quiet_median_ms'])} мс     •     максимум {num(stat['quiet_max_ms'])} мс",
        25,
        green,
        True,
    )
    t(
        70,
        952,
        f"Распознано {stat['correct_words']} из {len(rows)}. Преждевременных пауз {stat['early_holds']}. "
        + (
            "В пробе без человека возникла лишняя пауза."
            if stat["control_held"]
            else "В пробе без человека речь не прерывалась."
        ),
        21,
        ink,
    )
    t(
        48,
        1014,
        "Воспроизведение записей с тремя виртуальными путями эха, без физического микрофона и без действий на компьютере.",
        20,
        mute,
    )
    f.save(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--report", type=Path, default=Path("reports/voice_duplex.json"))
    a = p.parse_args()
    draw(json.loads(a.report.read_bytes()), a.out)
