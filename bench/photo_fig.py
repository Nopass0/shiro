"""Plot independently annotated targets against recorded camera predictions."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from scripts.open_puzzles import ROOT, digest


def plot(report, out, trial="models_learned"):
    d = json.loads(report.read_text("utf8"))
    lab = json.loads(Path("data/photo_labels.json").read_text("utf8"))
    data = d["results"][trial]
    page = Image.new("RGB", (1280, 1188), "#10151f")
    draw = ImageDraw.Draw(page)

    def title(pos, text, size=20, fill="#ebf2ff", bold=False):
        face = "Bold" if bold else "Regular"
        draw.text(
            pos,
            text,
            font=ImageFont.truetype("assets/fonts/NotoSans-" + face + ".ttf", size),
            fill=fill,
        )

    title((38, 18), "Широ   /   Где на фотографии нужная надпись?", 33, bold=True)
    title(
        (39, 80),
        f"{data['processed']} цель на семи снимках     ·     {data['hits']} попадание     ·     {data['wrong']} промах     ·     {data['missing']} без выбора",
        22,
        "#99c9ff",
    )
    title(
        (40, 123),
        "Рамка — разметка вручную. Круг — прогноз модели. Проверка по фотографиям, без кликов.",
        19,
        "#b0bccf",
    )
    for i, (k, j) in enumerate(
        [("330cc7e286c669d7", 0), ("abc86960879d2e09", 1), ("945782e585e04e0e", 2)]
    ):
        c = d["credits"][k]
        file = ROOT / (k + ".jpg")
        assert digest(file.read_bytes()) == c["sha256"]
        image = Image.open(file).convert("RGB")
        w, h, items = lab[k]
        name, x, y, r, b = items[j]
        res = data["measurements"][k]["answers"][j]
        hit, u, v = res
        color = "#6defb0" if hit else "#ff926c"
        top = 177 + 317 * i
        draw.line((40, top - 8, 1240, top - 8), fill="#374053")
        scale = min(380 / w, 240 / h)
        page.paste(
            image.resize(
                (round(scale * w), round(scale * h)), Image.Resampling.LANCZOS
            ),
            (40, top + 12),
        )
        for centerx, centery, sc, radius in [
            (40 + u * scale, top + 12 + v * scale, scale, 10),
            (670, top + 133, 2.5, 9),
        ]:
            if sc > 1:
                # Slice the existing frame for a deterministic detail panel.
                sx = image.width / w
                sy = image.height / h
                patch = image.crop(
                    ((u - 92) * sx, (v - 48) * sy, (u + 92) * sx, (v + 48) * sy)
                )
                page.paste(
                    patch.resize((460, 240), Image.Resampling.LANCZOS), (440, top + 13)
                )
                rect = [
                    centerx + (x - u) * sc,
                    centery + (y - v) * sc,
                    centerx + (r - u) * sc,
                    centery + (b - v) * sc,
                ]
                draw.rectangle(rect, outline="#222939", width=5)
                draw.rectangle(rect, outline="#ffe577", width=3)
            for radius2, co, thick in [(radius + 1, "#090d18", 5), (radius, color, 3)]:
                draw.ellipse(
                    (
                        centerx - radius2,
                        centery - radius2,
                        centerx + radius2,
                        centery + radius2,
                    ),
                    outline=co,
                    width=thick,
                )
            draw.ellipse(
                (centerx - 2, centery - 2, centerx + 2, centery + 2), fill=color
            )
        title((930, top + 20), name, 30, bold=True)
        title((930, top + 80), "Попадание" if hit else "Промах", 24, color, True)
        valid = data["measurements"][k]["answers"]
        title(
            (930, top + 132),
            f"На всём снимке   {sum(int(bool(a) and a[0]) for a in valid)}/{len(valid)}",
            19,
        )
        note = [
            "Найден «Пуск» в углу.",
            "Кнопка видна, но неактивна.",
            "Строка склеилась с соседней.",
        ][i]
        title((930, top + 177), note, 18, "#bdcbe1")
        title(
            (40, top + 266),
            "© " + c["author"] + "    ·    " + c["url"] + "    ·    CC BY 2.0",
            16,
            "#becadd",
        )
    title(
        (39, 1136),
        "Изменены масштаб и кадрирование, добавлена разметка.     https://creativecommons.org/licenses/by/2.0/",
        17,
        "#bdcbe1",
    )
    page.save(out)


if __name__ == "__main__":
    import sys

    plot(Path("reports/photo_targets.json"), sys.argv[1])
