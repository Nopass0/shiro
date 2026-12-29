"""Illustrate selected synthetic ListView rows after a recorded native run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from bench.window_list import ROOT, aggregate, frozen, selected
from shira.window_list import Selection, signature

INK = "#17263B"
TEXT = "#435771"
TEAL = "#08635C"
BLUE = "#3754DA"
PAPER = "#F2F5FA"
FONT = ROOT / "assets/fonts"


def write(art, x, y, text, size, color=INK, bold=False):
    path = FONT / ("NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf")
    art.text((x, y), text, fill=color, font=ImageFont.truetype(path, size), anchor="lt")


def example(directory, index, out):
    raw = (directory / "report.json").read_bytes()
    files = json.loads((ROOT / "reports/window-list-origin.json").read_text("utf8"))[
        "sha256"
    ]
    for name, checksum in files.items():
        if (
            name != Path(name).name
            or hashlib.sha256((directory / name).read_bytes()).hexdigest() != checksum
        ):
            raise ValueError("Fixture artifact changed")
    if raw.replace(b"\r\n", b"\n") != (
        ROOT / "reports/window-list-nt.json"
    ).read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("Expected the Windows Server 2025 report")
    report = json.loads(raw)
    if report["freeze"] != frozen() or aggregate(report["trials"]) != report["totals"]:
        raise ValueError("Matching report required")
    current, baseline = sorted(
        (v for v in report["trials"] if v["index"] == index),
        key=lambda x: x["method"],
        reverse=True,
    )
    if not current["ok"] or not current["highlight"] or not baseline["ok"]:
        raise ValueError("Not a successful live selection")
    prompt = current["prompt"]
    start, before, after = [
        cv2.imread(str(directory / f"case-{index:02}-{step}.png"))
        for step in ("start", "before", "after")
    ]
    point = Selection(*current["point"], tuple(current["box"]), signature(before))
    if not selected(before, after, point):
        raise ValueError("Cannot see selection")
    h, w = before.shape[:2]
    canvas = Image.new("RGB", (1560, 916), PAPER)
    art = ImageDraw.Draw(canvas)
    write(art, 46, 35, "ШИРО     /     ПОИСК В СПИСКЕ", 18, TEAL, True)
    write(art, 1178, 35, "WINDOWS SERVER 2025", 18, TEXT, True)
    write(
        art, 46, 82, f"Найти «{prompt}» среди {current['rows']} записей", 43, INK, True
    )
    write(
        art,
        46,
        153,
        "Экранные кадры учебного списка Win32. Все документы и суммы вымышлены.",
        22,
        TEXT,
    )
    width, height = 474, 410
    for j, (image, title) in enumerate(
        zip(
            (start, before, after),
            ("1     В начале списка", "2     После проверки", "3     После щелчка"),
            strict=True,
        )
    ):
        x = 46 + j * 496
        write(art, x, 216, title, 24, INK, True)
        scale = min(width / w, height / h)
        render = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).resize(
            (round(w * scale), round(h * scale)), Image.Resampling.LANCZOS
        )
        y = 267
        left = x + (width - render.width) // 2
        art.rounded_rectangle(
            (x - 4, y - 4, x + width + 4, y + height + 4), radius=6, fill="#DFE6EF"
        )
        canvas.paste(render, (left, y))
        if j == 1:
            l, t, r, b = point.box
            art.rectangle(
                (
                    left + l * scale,
                    y + t * scale - 2,
                    left + r * scale + 3,
                    y + b * scale + 2,
                ),
                outline=BLUE,
                width=3,
            )
    write(
        art,
        46,
        716,
        f"До выбора  {current['ms'] / 1000:.2f} с".replace(".", ","),
        28,
        TEAL,
        True,
    )
    write(
        art,
        543,
        716,
        f"Без кэша  {baseline['ms'] / 1000:.2f} с".replace(".", ","),
        28,
        INK,
        True,
    )
    write(art, 1039, 716, f"Точка  ({point.x}, {point.y})", 28, INK, True)
    write(
        art,
        46,
        779,
        f"Ши́ро проверила весь список, вернулась к строке и перечитала её. Нейросеть сделала {current['reads']} чтений вместо {baseline['reads']}.",
        21,
        TEXT,
    )
    write(
        art,
        46,
        827,
        "Синим на втором кадре показана подсказка. На третьем виден выбор самого списка после локального щелчка.",
        20,
        TEXT,
    )
    write(
        art,
        46,
        872,
        "GitHub Actions    ·    Задача 162638440843    ·    Артефакт 18161943225    ·    Только окно стенда",
        16,
        TEAL,
        True,
    )
    canvas.save(out / f"165-list-{index}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--save", type=Path, required=True)
    args = ap.parse_args()
    args.save.mkdir(exist_ok=True, parents=True)
    for index in (28, 5, 10):
        example(args.source, index, args.save)


if __name__ == "__main__":
    main()
