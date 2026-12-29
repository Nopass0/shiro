"""Diagnostic plots of four opt-in preview results on CC BY photographs after scoring.

No arbitrary file or URL inputs. For each example one unmodified stored frame
goes through camera.inspect. The figure crops only for readability after
evaluation, reprojects the answer, and retains the source attribution.
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bench.window_lens_eval import grade, original
from bench.window_panel_demo import packet
from bench.window_swift_cache import registry
from scripts.open_puzzles import CC, ROOT, digest
from shira.camera import Camera

EXAMPLES = (
    ("b506bbadd6cad99d", "Quick Search", (88, 176, 807, 670)),
    ("0241a42eb1176bf5", "New Registered Customers", (145, 85, 731, 497)),
    ("fa94a6e2a2a63bb5", "053.8", (166, 31, 862, 562)),
    ("46045007b002cb56", "90s", (52, 211, 760, 671)),
)


def draw(photo, record, target, result, crop, number, save):
    obj = next(iter(result["objects"]), None)
    box = obj["bbox"] if obj else None
    task = next(t for t in original(record["text"]) if t.text == target)
    outcome = grade([task], [box], photo.shape)[0]
    print(number, target, outcome)
    width, height = 1496, 945
    dark, muted, green, blue = "#152238", "#4E617C", "#046A61", "#4050E1"
    paper = Image.new("RGB", (width, height), "#F3F5F8")
    art = ImageDraw.Draw(paper)

    def label(x, y, text, size, color=dark, *, bold=False):
        weight = "Bold" if bold else "Regular"
        face = ImageFont.truetype(f"assets/fonts/NotoSans-{weight}.ttf", size)
        art.text((x, y), text, fill=color, font=face, anchor="lt")

    label(47, 40, "ШИРО     /     ФОТОГРАФИИ", 18, green, bold=True)
    label(1166, 40, f"ПРИМЕР     {number:02d}     /     04", 18, muted, bold=True)
    label(47, 87, f"Найти «{target}»", 44, bold=True)
    w, h = record["size"]
    label(
        47,
        157,
        f"Вход модели — целое фото {w} × {h}. На рисунке увеличен фрагмент уже после поиска.",
        22,
        muted,
    )
    x0, y0 = crop[:2]
    scene = Image.fromarray(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB))
    image = scene.crop(crop)
    scale = min(854 / image.width, 612 / image.height)
    size = tuple(round(s * scale) for s in image.size)
    frame = image.resize(size, Image.Resampling.LANCZOS)
    left = 47 + (854 - frame.width) // 2
    top = 217 + (612 - frame.height) // 2
    art.rounded_rectangle((47, 217, 901, 829), radius=6, fill="#202836")
    paper.paste(frame, (left, top))
    x = 934
    art.rounded_rectangle((x, 217, width - 47, 829), radius=20, fill="#FFFFFF")
    x += 32
    status = {
        "hit": "Попадание в подпись",
        "wrong": "Ошибка наведения",
        "skip": "Без подсказки",
    }
    label(
        x, 255, status[outcome], 28, green if outcome == "hit" else "#914217", bold=True
    )
    if box is not None:
        p = np.array(box).reshape(2, 2) * [w - 1, h - 1]
        centre = p.mean(0)
        (x2, y2), (x3, y3) = (p - [x0, y0]) * scale + [left, top]
        if not (
            left <= x2 < x3 < left + frame.width and top <= y2 < y3 < top + frame.height
        ):
            raise ValueError("Answer outside illustration")
        art.rounded_rectangle(
            (x2 - 5, y2 - 5, x3 + 5, y3 + 5), radius=6, outline="white", width=7
        )
        art.rounded_rectangle(
            (x2 - 5, y2 - 5, x3 + 5, y3 + 5), radius=6, outline=blue, width=4
        )
        label(x, 321, "Под лупой", 20, muted)
        dx = max(55, 0.5 * (p[1, 0] - p[0, 0]) + 15)
        delta = np.array([dx, dx * 0.36])
        detail = scene.crop((*list(centre - delta), *list(centre + delta))).resize(
            (450, 162), Image.Resampling.BICUBIC
        )
        paper.paste(detail, (x, 365))
        label(x, 566, "Ши́ро прочитала", 20, muted)
        label(
            x,
            607,
            "«" + obj["label"] + "»",
            30 if len(obj["label"]) < 23 else 25,
            bold=True,
        )
    elif target == "90s":
        label(x, 336, "На фото две такие отметки.", 23, muted)
        label(x, 386, "Крупная над осью в центре", 23, muted)
        label(x, 422, "и мелкая в нижнем окне.", 23, muted)
        label(x, 528, "До перепроверки модель", 23, muted)
        label(x, 564, "показывала нижнюю.", 23, muted)
    for n, line in enumerate(textwrap.wrap(result["text"], width=32)):
        label(x, 678 + n * 34, line, 22)
    label(47, 856, f"Фото © {record['author']}   ·   {record['url']}", 17, muted)
    label(
        47,
        900,
        f"CC BY 2.0   ·   {CC}   ·   Кадрирование, увеличение, метки   ·   Повтор после проверки",
        16,
        muted,
    )
    paper.save(save / f"166-swift-{number}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", type=Path, required=True)
    args = ap.parse_args()
    args.save.mkdir(parents=True, exist_ok=True)
    rows = dict(registry())
    camera = Camera(None, Path("models"))
    for i, (key, query, crop) in enumerate(EXAMPLES, 1):
        row = rows[key]
        src = (ROOT / (key + ".jpg")).read_bytes()
        if digest(src) != row["sha256"]:
            raise ValueError("Source changed")
        bgr = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR)
        reply = camera.inspect(
            {**packet(bgr, query), "whole_frame": True, "repeat": False}
        )
        if reply.get("error") or reply.get("ocr") or len(reply["objects"]) > 1:
            raise RuntimeError("Unexpected IPC response")
        draw(bgr, row, query, reply, crop, i, args.save)


if __name__ == "__main__":
    main()
