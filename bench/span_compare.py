"""Aggregate comparable optimizer runs, preserving raw measurements and hyperparameters."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def collect(inputs):
    modes = {}
    baseline = None
    for root in inputs:
        record = json.loads((root / "training.json").read_text("utf8"))
        common = {k: record[k] for k in ("train", "windows", "dev", "steps", "params")}
        common.update(record["arguments"])
        key = common.pop("optim")
        if key in modes or "from_sha256" in record or (baseline and baseline != common):
            raise ValueError("incomparable training runs")
        best = record["chosen"]
        metrics = record["metrics"]
        if len(metrics) != common["epochs"] or not 1 <= best <= len(metrics):
            raise ValueError("incomplete training run")
        modes[key] = {
            "chosen_epoch": best,
            "optimizer_bytes": record["optimizer_bytes"],
            "best_sha256": hashlib.sha256(
                (root / "best.safetensors").read_bytes()
            ).hexdigest(),
            "epochs": metrics,
        }
        baseline = common
    if set(modes) != {"packed", "shira", "adam"}:
        raise ValueError("expected AdamW, ShiraStep, PackedStep")
    return {
        "dataset": "Russian TyDi QA GoldP train, held out by original article title",
        "common": baseline,
        "notes": [
            "Unfiltered source-span EM and normalized token F1. Every sample counts, including abstentions. No use of validation to choose a checkpoint.",
            "Elapsed seconds include concurrent jobs. Do not compare speed across runs.",
            "Size covers persistent optimizer tensors only, excluding parameters, gradients, transient workspaces and Python objects.",
        ],
        "runs": modes,
    }


def image(data, path):
    from PIL import Image, ImageDraw, ImageFont

    base = "/usr/share/fonts/truetype/noto/NotoSans-"
    colors = ["#405470", "#0b7b70", "#a74f22"]
    names = ["AdamW", "ShiraStep", "PackedStep"]
    runs = [data["runs"][k] for k in ("adam", "shira", "packed")]
    img = Image.new("RGB", (1480, 880), "#f6f8fc")
    g = ImageDraw.Draw(img)
    dark = "#10233b"
    soft = "#51637a"

    def label(x, y, s, font=24, color=dark, bold=False, anchor="lt"):
        face = "Bold" if bold else "Regular"
        f = ImageFont.truetype(base + face + ".ttf", font)
        g.text((x, y), s, fill=color, font=f, anchor=anchor)

    def num(x, d=2):
        return f"{x:.{d}f}".replace(".", ",")

    label(
        66, 47, "Ши́ро    /    Эксперимент с памятью оптимизатора", 22, "#0c7369", True
    )
    label(64, 95, "Чем обходится сжатие до четырёх бит", 48, dark, True)
    label(
        66,
        171,
        "Одна модель чтения, 2 363 330 обучаемых весов. Проверка на 639 русских вопросах TyDi QA.",
        25,
        soft,
    )
    for x0, x1 in ((54, 698), (722, 1426)):
        g.rounded_rectangle(
            (x0, 228, x1, 698), radius=24, fill="#ffffff", outline="#dae1eb", width=2
        )
    label(88, 264, "Память состояния", 28, dark, True)
    label(88, 310, "МБ, без весов и градиентов", 21, soft)
    label(754, 264, "Качество извлечённой цитаты", 28, dark, True)
    label(754, 310, "F1 по словам, шкала от 35 до 55 %", 21, soft)
    for i, (name, color, run) in enumerate(zip(names, colors, runs, strict=True)):
        y = 370 + 98 * i
        label(88, y, name, 25, color, True)
        amount = run["optimizer_bytes"] / 1e6
        label(651, y, num(amount) + " МБ", 24, color, True, "rt")
        g.rounded_rectangle((88, y + 40, 650, y + 62), 10, fill="#eff2f6")
        g.rounded_rectangle(
            (88, y + 40, 88 + round(amount * 562 / 20), y + 62), 10, fill=color
        )

    def y_at(value):
        return 617 - (value - 35) * 12.3

    for mark in (35, 40, 45, 50, 55):
        y = round(y_at(mark))
        label(798, y, str(mark), 19, soft, anchor="rm")
        g.line((820, y, 1260, y), fill="#d9e0ea", width=2)
    for ep in range(5):
        x = 829 + ep * 106
        label(x, 649, str(ep + 1), 19, soft, anchor="mt")
    label(1379, 648, "Эпоха", 19, soft, anchor="rt")
    positions = []
    for i, (run, color) in enumerate(zip(runs, colors, strict=True)):
        points = [
            (829 + j * 106, round(y_at(m["f1"] * 100)))
            for j, m in enumerate(run["epochs"])
        ]
        g.line(points, fill=color, width=4)
        for x, y in points:
            g.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
        end = points[-1][1]
        y = 381 + 35 * i
        g.line((1259, end, 1286, y, 1297, y), fill=color, width=2)
        label(1306, y, num(run["epochs"][-1]["f1"] * 100), 20, color, True, "lm")
        positions.append(end)
    ratio = runs[0]["optimizer_bytes"] / runs[-1]["optimizer_bytes"]
    delta = 100 * (runs[0]["epochs"][-1]["f1"] - runs[-1]["epochs"][-1]["f1"])
    label(
        65,
        737,
        f"У PackedStep в {num(ratio, 1)} раза меньше памяти состояния. F1 ниже AdamW на {num(delta)} п. п.",
        28,
        dark,
        True,
    )
    label(
        65,
        798,
        "Один запуск на метод, 2 100 шагов. Сравнение скорости потребует одинаковой фоновой нагрузки.",
        22,
        soft,
    )
    img.save(path, optimize=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("inputs", nargs=3, type=Path)
    p.add_argument("--image", type=Path)
    a = p.parse_args()
    data = collect(a.inputs)
    a.output.write_text(json.dumps(data, indent=2) + "\n", "utf8")
    if a.image:
        image(data, a.image)
