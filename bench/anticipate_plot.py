"""Measured times at 16 kHz input block boundaries. Optional Windows duplex overlay."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from bench.vocal_chart import face


def draw(path, report=Path("reports/early_voice_check.json")):
    data = json.loads(report.read_bytes())
    h = data["learned"]
    img = Image.new("RGB", (2640, 1760), "#F0F5F8")
    d = ImageDraw.Draw(img)
    ink = "#112844"
    mute = "#48637A"
    accent = "#03796F"

    def text(x, y, s, size=20, color=ink, bold=False, anchor="lm"):
        d.text((x * 2, y * 2), s, anchor=anchor, font=face(size, bold), fill=color)

    def rect(x, y, w, h, c, r=0):
        d.rounded_rectangle((x * 2, y * 2, (x + w) * 2, (y + h) * 2), r * 2, fill=c)

    def num(v):
        return f"{v:.1f}".replace(".", ",")

    text(
        52, 43, "SHIRO    /    ПЕРЕБИВАНИЕ      •      497 ПАРАМЕТРОВ", 18, accent, True
    )
    text(50, 98, "Когда Ши́ро уступает слово", 45, ink, True)
    text(
        52,
        150,
        "От первого звука речи до решения сделать голос тише. Медиана на 840 примерах с подтверждённой речью.",
        20,
        mute,
    )
    rect(46, 188, 1228, 330, "white", 18)
    for i, (label, v, c) in enumerate(
        [
            ("Обычная пауза", h["native_onset_ms"], "#9AAAC3"),
            ("Порог на одном кадре", data["p"]["lead_onset_ms"], "#657FBF"),
            ("Порог на двух кадрах", data["pair"]["lead_onset_ms"], "#657FBF"),
            ("Обученная сеть", h["lead_onset_ms"], accent),
        ]
    ):
        y = 246 + i * 70
        text(80, y, label, 22, ink, True)
        rect(399, y - 12, 670, 24, "#F3F6F9", 6)
        rect(399, y - 12, 670 * v[1] / 120, 24, c, 6)
        text(1230, y, num(v[1]) + " мс", 26, accent if i == 3 else ink, True, "rm")
    rect(46, 544, 1228, 222, ink, 18)
    text(81, 588, "Насколько раньше сработала сеть", 23, "white", True)
    for j, (ms, n) in enumerate(zip((0, 32, 64, 96), h["saves"])):
        x = 82 + j * 293
        text(x, 645, str(n), 38, "#84E3D4", True)
        text(x, 703, f"на {ms} мс" if ms else "выигрыша нет", 20, "#E2EDF7")
    text(
        50,
        811,
        f"Лишнее приглушение на фоне или эхе в {h['nuisance']} из {h['noise']} проб. Полная пауза всё ещё ждёт подтверждения.",
        20,
        ink,
        True,
    )
    text(
        50,
        850,
        "Записи русской речи с моделированием комнаты. Задержка вывода на колонки в это время не входит.",
        18,
        mute,
    )
    img.resize((1320, 880), Image.Resampling.LANCZOS).save(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    draw(p.parse_args().output)
