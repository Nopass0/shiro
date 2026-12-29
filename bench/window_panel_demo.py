"""Display actual Camera.inspect replies on our fictional Win32 forms only."""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from bench.window_photo import MODELS, TARGET, VISION, fixtures, grade, overlay
from shira.camera import Camera
from shira.ocr import OCR

# A top-left, top-right, bottom-right, bottom-left rendering transform.
# It is known only to the test generator and point grader.
SURFACE = np.float32([[0.080, 0.081], [0.902, 0.198], [0.938, 0.819], [0.138, 0.930]])


def screen_image(image):
    h, w = 650, 966
    x, y = np.meshgrid(np.arange(w) / w, np.arange(h) / h)
    shade = np.clip(1 - y * 0.6 - x * 0.25 + 0.18 * np.cos(4 * x + 3 * y), 0.0, 1.0)[
        ..., None
    ]
    bg = np.asarray(
        np.float32([59, 48, 42]) + np.float32([73, 81, 92]) * shade, np.uint8
    )
    corners = SURFACE * np.float32([w - 1, h - 1])
    center = corners.mean(0)
    for scale, color in (
        (1.082, (32, 31, 29)),
        (1.071, (56, 51, 48)),
        (1.065, (22, 20, 20)),
    ):
        cv2.fillConvexPoly(
            bg,
            np.int32((corners - center) * scale + center),
            color,
            lineType=cv2.LINE_AA,
        )
    return overlay(bg, SURFACE, image)


def packet(frame, target):
    return {
        "cmd": "camera",
        "op": "inspect",
        "seq": 1,
        "width": frame.shape[1],
        "height": frame.shape[0],
        "repeat": True,
        "target": target,
        "rgb": base64.b64encode(np.ascontiguousarray(frame[:, :, ::-1])).decode(
            "ascii"
        ),
    }


def draw(result, frame, idx, query, filename):
    from PIL import Image, ImageDraw, ImageFont

    text = "#172235"
    muted = "#50617B"
    teal = "#056F67"
    blue = "#5E74FF"
    paper = Image.new("RGB", (1480, 932), "#F4F5F8")
    art = ImageDraw.Draw(paper)

    def label(pos, s, px, fg=text, bold=False):
        name = "Bold" if bold else "Regular"
        face = ImageFont.truetype(f"assets/fonts/NotoSans-{name}.ttf", px)
        art.text(pos, s, fill=fg, font=face, anchor="lt")

    label((48, 40), "ШИРО     /     ЗРЕНИЕ", 18, teal, True)
    label((1248, 40), f"ОПЫТ    {idx:02d}    /    05", 18, muted, True)
    label((48, 83), "Найти подпись под углом", 43, text, True)
    l, t = 48, 165
    h, w = frame.shape[:2]
    paper.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (l, t))
    predicted = result.get("quad")
    if predicted:
        points = [
            (round(x * (w - 1)) + l, round(y * (h - 1)) + t) for x, y in predicted
        ]
        art.line([*points, points[0]], blue, 3)
        for x, y in points:
            art.ellipse(
                (x - 6, y - 6, x + 6, y + 6), fill=blue, outline="white", width=2
            )
    for item in result.get("objects", []):
        x, y, r, b = np.float32(item["bbox"]) * [w, h, w, h] + [l, t, l, t]
        art.rounded_rectangle(
            (x - 6, y - 4, r + 5, b + 4), radius=7, outline="#103645", width=6
        )
        art.rounded_rectangle(
            (x - 6, y - 4, r + 5, b + 4), radius=7, outline="#46E1B0", width=3
        )
    art.rounded_rectangle((1042, t, 1432, t + h), radius=22, fill="white")
    x = 1073
    label((x, t + 39), "ЗАПРОС", 16, muted, True)
    label((x, t + 83), query, 28, text, True)
    art.line((x, t + 154, 1398, t + 154), "#DFE4EE", 2)
    found = bool(result.get("objects"))
    label((x, t + 192), "ПОДСКАЗКА", 16, muted, True)
    title = "Цель найдена" if found else "Без выделения"
    label((x, t + 231), title, 28, teal if found else "#9B5218", True)
    if found:
        label((x, t + 289), "Рамка получена из ответа", 19, text)
        label((x, t + 318), "локальной модели.", 19, text)
        box = result["objects"][0]["bbox"]
        u = round((box[0] + box[2]) * w / 2)
        v = round((box[1] + box[3]) * h / 2)
        label((x, t + 370), f"Центр    ({u}, {v}) px", 20, text, True)
        label((x, t + 404), f"Кадр     {w} × {h} px", 18, muted)
    else:
        lines = (
            ("Есть похожие подписи.", "Единственную точку", "подтвердить не удалось.")
            if "несколько" in result.get("text", "")
            else ("Совпадение не прошло", "проверку на этом кадре.", "")
        )
        for j, line in enumerate(lines):
            if line:
                label((x, t + 288 + 31 * j), line, 19, text)
    art.line((x, t + 468, 1398, t + 468), "#DFE4EE", 2)
    for j, (s, c) in enumerate([("Граница экрана", blue), ("Точная подпись", teal)]):
        yy = t + 511 + j * 49
        art.rounded_rectangle(
            (x, yy + 2, x + 21, yy + 15), radius=3, outline=c, width=3
        )
        label((x + 36, yy), s, 18, muted)
    label(
        (l, 854),
        "Учебный кадр Win32 с имитацией наклона камеры. Проверяется наведение без щелчка.",
        20,
        muted,
    )
    if filename:
        paper.save(filename)


def cases():
    for page, kind, image, items in fixtures():
        if kind == "positive" or page == 3:
            yield page, kind, screen_image(image), items


def run(path):
    cv2.setNumThreads(1)
    camera = Camera(VISION, MODELS)
    camera.reader = OCR(VISION, threads=1)
    if path:
        path.mkdir(parents=True, exist_ok=True)
    outcomes = []
    for i, (page, kind, frame, items) in enumerate(cases()):
        query = "Сводная таблица" if page == 2 and kind == "positive" else TARGET
        ask = packet(frame, query)
        start = time.perf_counter()
        result = camera.inspect(ask)
        duration = round((time.perf_counter() - start) * 1e3, 1)
        guesses = result.get("objects", [])
        actual = grade(
            frame,
            SURFACE,
            page,
            dict(items)[query],
            guesses[0]["bbox"] if len(guesses) == 1 else None,
        )
        print(
            i + 1,
            kind,
            actual,
            duration,
            result.get("text") or result.get("error"),
            flush=True,
        )
        if path:
            draw(result, frame, i + 1, query, path / f"136-panel-{i + 1}.png")
        outcomes.append(
            {
                "page": page,
                "condition": kind,
                "query": query,
                "result": actual,
                "ms": duration,
                "response": result,
            }
        )
        if camera.caption:
            assert not camera.caption.index.cache
    if path:
        (path / "136-panel-replies.json").write_text(
            json.dumps(outcomes, indent=2, ensure_ascii=False) + "\n", "utf8"
        )
    return outcomes


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    out = p.add_mutually_exclusive_group()
    out.add_argument("--save", type=Path)
    out.add_argument("--rgb", action="store_true")
    a = p.parse_args()
    if a.rgb:
        cv2.setNumThreads(1)
        for _, _, frame, _ in cases():
            sys.stdout.buffer.write(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes())
    else:
        run(a.save)
