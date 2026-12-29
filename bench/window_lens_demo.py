"""Compare actual one-shot preview replies on a fixed, public demonstration form.

The source is the synthetic Win32 client area captured in the development set.
There is no optical camera or desktop capture here. Only the control labels
and answers used to illustrate this demo may be printed or saved.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from bench.window_lens_eval import forms, grade
from bench.window_panel_demo import SURFACE, packet, screen_image
from shira.camera import Camera
from shira.panel import UNIT

QUERIES = ("Смета 387", "91 783,26", "Согласовано", "Смета 370")


def fixture():
    img, tasks = list(forms("dev"))[1]
    transformed = screen_image(img)
    h, w = transformed.shape[:2]
    l, t, r, b = 119, 126, 867, 595
    quad = np.float32((SURFACE * [w - 1, h - 1] - [l, t]) / [r - l - 1, b - t - 1])
    answers = {q.text: q for q in tasks}
    return (
        np.ascontiguousarray(transformed[t:b, l:r]),
        [answers[q] for q in QUERIES],
        img.shape,
        cv2.getPerspectiveTransform(quad, UNIT),
    )


def preview():
    frame, queries, shape, back = fixture()
    camera = Camera(None, Path("models"))
    for q in queries:
        request = packet(frame, q.text)
        request.update(whole_frame=True, repeat=False)
        result = camera.inspect(request)
        if result.get("error") or result.get("quad") or result.get("ocr"):
            raise RuntimeError("Expected a single frame preview")
        if len(result["objects"]) > 1 or "click" in result or "action" in result:
            raise RuntimeError("Only an optional point is permitted")
        obj = next(iter(result["objects"]), None)
        box = obj["bbox"] if obj else None
        answer = grade([q], [box], shape, back)[0]
        yield frame, q.text, result, answer


def main():
    ap = argparse.ArgumentParser()
    destination = ap.add_mutually_exclusive_group(required=True)
    destination.add_argument("--save", type=Path)
    destination.add_argument("--rgb", action="store_true")
    args = ap.parse_args()
    if args.rgb:
        cv2.setNumThreads(1)
        img, _, _, _ = fixture()
        sys.stdout.buffer.write(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).tobytes())
        return
    args.save.mkdir(parents=True, exist_ok=True)
    samples = []
    for index, (img, target, result, outcome) in enumerate(preview()):
        print(target, outcome)
        samples.append({"target": target, "outcome": outcome, "reply": result})
        draw(img, target, result, index, args.save / f"156-lens-{index + 1}.png")
    (args.save / "demo.json").write_text(
        json.dumps(samples, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        "utf8",
    )
    if [s["outcome"] for s in samples] != ["hit", "hit", "reject", "reject"]:
        raise SystemExit("Unexpected recognition result")


def draw(img, target, result, index, where):
    from PIL import Image, ImageDraw, ImageFont

    width, height = 1472, 822
    dark, muted, green, blue = "#152238", "#4E617C", "#046A61", "#4050E1"
    paper = Image.new("RGB", (width, height), "#F3F5F8")
    art = ImageDraw.Draw(paper)

    def label(x, y, text, size, color=dark, *, bold=False):
        weight = "Bold" if bold else "Regular"
        font = ImageFont.truetype(f"assets/fonts/NotoSans-{weight}.ttf", size)
        art.text((x, y), text, font=font, fill=color, anchor="lt")

    label(48, 39, "ШИРО     /     КАМЕРА", 18, green, bold=True)
    label(1235, 39, f"СНИМОК    {index + 1:02d}    /    04", 18, muted, bold=True)
    label(48, 87, f"Найти «{target}»", 44, bold=True)
    label(
        48, 157, "Часть монитора за границей снимка. Углы экрана не указаны.", 23, muted
    )
    origin = 48, 222
    scene = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    frame = scene.resize((844, 529), Image.Resampling.LANCZOS)
    paper.paste(frame, origin)
    x = 936
    art.rounded_rectangle((x, 222, width - 48, 751), radius=20, fill="#FFFFFF")
    x += 32
    obj = next(iter(result["objects"]), None)
    if obj is not None:
        box = obj["bbox"]
        l, t, r, b = [
            round(origin[j % 2] + value * (frame.size[j % 2] - 1))
            for j, value in enumerate(box)
        ]
        art.rounded_rectangle(
            (l - 5, t - 5, r + 5, b + 5), radius=6, outline="#FFFFFF", width=6
        )
        art.rounded_rectangle(
            (l - 5, t - 5, r + 5, b + 5), radius=6, outline=blue, width=3
        )
        label(x, 256, "Одна подсказка", 29, green, bold=True)
        label(x, 320, "Участок под лупой", 20, muted)
        cx, cy = 0.5 * (l + r) - origin[0], 0.5 * (t + b) - origin[1]
        dx = max(80, 0.5 * (r - l) + 18)
        dy = 0.39 * dx
        detail = frame.crop((cx - dx, cy - dy, cx + dx, cy + dy)).resize(
            (424, 165), Image.Resampling.BICUBIC
        )
        paper.paste(detail, (x, 362))
        label(x, 571, "Ши́ро прочитала", 20, muted)
        label(x, 614, "«" + obj["label"] + "»", 31, bold=True)
        label(x, 696, "Щелчков мышью нет.", 21, muted)
    else:
        label(x, 256, "Без подсказки", 29, "#914217", bold=True)
        label(x, 330, "Ответ Широ", 20, muted)
        chunks, line = [], ""
        for s in result["text"].split():
            if len(line + " " + s) > 29:
                chunks.append(line)
                line = ""
            line = (line + " " + s).strip()
        chunks.append(line)
        for n, part in enumerate(chunks):
            label(x, 376 + 36 * n, part, 24)
        label(x, 567, "Проверка по разметке", 20, muted)
        note = (
            "Есть две одинаковые подписи."
            if index == 2
            else "Такого номера в окне нет."
        )
        label(x, 611, note, 22, bold=True)
        label(x, 696, "Щелчков мышью нет.", 21, muted)
    label(
        48,
        780,
        "Учебное окно Windows Server 2025. Наклон и обрезка смоделированы. Показан фактический ответ системы.",
        17,
        muted,
    )
    paper.save(where)


if __name__ == "__main__":
    main()
