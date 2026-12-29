"""A compact scorecard from the real held-out recorder evaluation."""

import json
import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


@lru_cache
def face(size, bold=False):
    return ImageFont.truetype(
        "assets/fonts/NotoSans-" + ("Bold" if bold else "Regular") + ".ttf", size * 2
    )


def render(where, report=Path("reports/vocal_events.json")):
    data = json.loads(report.read_text())
    a, b = data["before"], data["after"]

    def pct(u, n):
        return f"{100 * u / n:.1f}".replace(".", ",") + "%"

    img = Image.new("RGB", (2680, 1940), "#f2f5f8")
    draw = ImageDraw.Draw(img)
    ink = "#0f233b"
    old = "#8191af"
    mute = "#486076"
    new = "#007e72"
    red = "#a6402e"
    blue = "#2443a6"

    def text(x, y, s, size=21, c=ink, bold=False, anchor="lm"):
        draw.text((x * 2, y * 2), str(s), font=face(size, bold), anchor=anchor, fill=c)

    def box(x, y, w, h, c, r=0):
        draw.rounded_rectangle((x * 2, y * 2, (w + x) * 2, (h + y) * 2), r * 2, fill=c)

    text(
        54,
        47,
        "ШИ́РО    /    СЛУХ                                        574 ДИКТОРА ВНЕ ОБУЧЕНИЯ",
        16,
        blue,
        True,
    )
    text(54, 101, "Какие звуки Ши́ро узнала на слух", 42, ink, True)
    text(
        54,
        155,
        "3 589 записей VocalSound. Есть хотя бы один верный сигнал с оценкой от 0,38.",
        24,
        mute,
    )
    box(48, 195, 1244, 487, "#ffffff", 22)
    text(77, 233, "Звук", 17, mute, True)
    text(326, 233, "Доля записей", 17, mute, True)
    text(878, 233, "Было", 17, old, True, "rm")
    text(1018, 233, "Стало", 17, new, True, "rm")
    text(1248, 233, "Обнаружено", 17, mute, True, "rm")
    names = ["Смех", "Вздох", "Кашель", "Покашливание", "Чихание", "Шмыганье носом"]
    for i, (k, label) in enumerate(zip(a["vocal_by_label"], names, strict=True)):
        v = a["vocal_by_label"][k]
        w = b["vocal_by_label"][k]
        n = w["clips"]
        before = v["any_matching_watch"]
        after = w["any_matching_watch"]
        color = new if after > before else red
        y = 286 + 66 * i
        if i > 0:
            box(76, y - 31, 1184, 1, "#e9eef2")
        text(76, y, label, 22, ink, True)
        for j, tone, score in ((0, old, before), (1, color, after)):
            yy = y - 11 + 15 * j
            box(326, yy, 415, 9, "#edf1f6", 4)
            if score:
                box(326, yy, max(3, round(415 * score / n)), 9, tone, 4)
        text(878, y, pct(before, n), 22, old, True, "rm")
        text(1018, y, pct(after, n), 23, color, True, "rm")
        text(1248, y, f"{after} из {n}", 22, ink, False, "rm")
    box(76, 651, 1184, 1, "#e9eef2")
    box(48, 700, 1244, 149, ink, 22)
    for j, (key, label) in enumerate(
        (
            ("any_matching_watch", "Верный сигнал"),
            ("wrong_watch_possible", "Хотя бы один лишний сигнал"),
        )
    ):
        x = 80 + 615 * j
        text(x, 741, label, 20, "#dce8ed", True)
        p, q = (r["vocal_480ms"][key] for r in (a, b))
        text(x, 794, f"с {p:,} до {q:,}".replace(",", " "), 37, "#80e8cc", True)
    text(
        54,
        892,
        "Один отрывок может содержать оба вида сигналов. У кашля и чихания есть потери.",
        20,
        ink,
    )
    text(
        54,
        932,
        "Сравнение с прошлым обработчиком. Анализ аудиофайлов по 975 мс с шагом 480 мс.",
        19,
        mute,
    )
    img.resize((1340, 970), Image.Resampling.LANCZOS).save(where)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
