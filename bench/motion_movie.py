"""A time-aligned telemetry replay. No source game assets are rendered."""

from __future__ import annotations

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = "#101a27"
PANEL = "#1a293a"
BAND = "#26394e"
GRID = "#32465b"
INK = "#f1f7fc"
SUB = "#a8bcd1"
USER = "#6dccfe"
NET = "#a2e4ad"
WARM = "#fac578"
W, H = 1280, 720


@lru_cache
def font(size, bold=False):
    return ImageFont.truetype(
        f"assets/fonts/NotoSans-{'Bold' if bold else 'Regular'}.ttf", size
    )


def track(draw, frame, num, x, y, title, ink, history):
    def t(xx, yy, text, k=18, c=INK, b=False):
        draw.text((xx, yy), text, font=font(k, b), fill=c, anchor="mm")

    draw.rounded_rectangle((x, y, x + 550, y + 220), 18, fill=PANEL)
    draw.text((x + 18, y + 15), title, font=font(20, True), fill=ink)
    for label, col, row, index, width in [
        ("W", 1, 0, 0, 48),
        ("A", 0, 1, 2, 48),
        ("S", 1, 1, 1, 48),
        ("D", 2, 1, 3, 48),
        ("ПРОБЕЛ", 0, 2, 4, 164),
        ("CTRL", 3, 0, 5, 72),
        ("SHIFT", 3, 1, 6, 72),
    ]:
        enabled = frame[index] > 0.5
        xx = x + 20 + 58 * col
        yy = y + 55 + row * 51
        draw.rounded_rectangle(
            (xx, yy, xx + width, yy + 41), 8, fill=ink if enabled else BAND
        )
        t(
            xx + width / 2,
            yy + 19,
            label,
            15 if len(label) > 1 else 19,
            BG if enabled else SUB,
            True,
        )
    t(x + 230, y + 176, "Шаг", 14, SUB)
    t(x + 230, y + 195, str(num), 14, INK)
    a = x + 388
    b = y + 115
    for rad in [64, 35]:
        draw.ellipse((a - rad, b - rad, a + rad, b + rad), outline=GRID, width=1)
    draw.line((a - 108, b, a + 108, b), fill=GRID, width=1)
    draw.line((a, b - 67, a, b + 67), fill=GRID, width=1)
    for i, (pitch, yaw) in enumerate(history):
        u = a + np.clip(yaw, -12, 12) * 8
        v = b + np.clip(pitch, -8, 8) * 8
        col = (
            ink if i + 1 == len(history) else ("#356b88" if ink == USER else "#497263")
        )
        r = 5 if i + 1 == len(history) else 2
        if r == 5:
            draw.line((a, b, u, v), fill=ink, width=3)
        draw.ellipse((u - r, v - r, u + r, v + r), fill=col)
    t(a + 13, y + 195, f"X {frame[-1]:+.1f}°     Y {frame[-2]:+.1f}°", 16, INK, True)


def image(x, y, pred, i, first, end, episode):
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)

    def t(u, v, text, k=18, c=INK, b=False):
        d.text((u, v), text, font=font(k, b), fill=c)

    t(36, 22, "Ши́ро  /  движение и поворот", 30, INK, True)
    t(
        38,
        68,
        "Разбор записи Minecraft    ·    20 шагов в секунду    ·    один проход по кадрам",
        17,
        SUB,
    )
    t(
        1030,
        31,
        f"{(i - first) / 20:05.2f}  /  {(end - first) / 20:.0f} с",
        25,
        USER,
        True,
    )
    track(d, y[i], i, 36, 119, "Человек", USER, y[max(first, i - 11) : i + 1, -2:])
    track(
        d,
        pred[i],
        i,
        36,
        353,
        "Ши́ро  ·  прогноз Java",
        NET,
        pred[max(first, i - 11) : i + 1, -2:],
    )
    d.rounded_rectangle((605, 119, 1242, 573), 18, fill=PANEL)
    t(625, 133, "Сдвиг изображения по 24 областям", 20, INK, True)
    t(625, 167, "Стрелка идёт от найденной области к её прежней позиции.", 15, SUB)
    fields = x[i, :240].reshape(4, 6, 10)
    for r in range(4):
        for c in range(6):
            f = fields[r, c]
            xx = 626 + c * 99
            yy = 211 + r * 73
            level = int(np.clip(25 + (f[0] + 1.25) * 13, 20, 80))
            color = (level, level + 14, level + 28)
            d.rounded_rectangle((xx, yy, xx + 92, yy + 66), 8, color)
            a = xx + 46
            b = yy + 33
            u = a + np.clip(f[5] * 19, -38, 38)
            v = b + np.clip(f[6] * 19, -27, 27)
            fill = USER if f[7] > 0.18 else SUB
            d.line((a, b, u, v), fill=fill, width=3)
            d.ellipse((u - 3, v - 3, u + 3, v + 3), fill=fill)
    t(625, 516, "Светлее ячейка — ярче участок кадра.", 15, SUB)
    t(625, 539, "Синие метки показывают более уверенное совпадение.", 15, SUB)
    t(38, 590, "Вперёд + прыжок + поворот", 16, INK, True)
    t(625, 590, "X — вправо, Y — вниз. Углы указаны за один шаг.", 16, SUB)
    span = end - first
    for label, values, ink, top in [("Игрок", y, USER, 625), ("Ши́ро", pred, NET, 651)]:
        t(38, top - 3, label, 15, ink, True)
        d.rounded_rectangle((126, top, 1240, top + 14), 5, BAND)
        emit = (
            (values[first:end, 0] > 0.5)
            & (values[first:end, 4] > 0.5)
            & (np.abs(values[first:end, -1]) >= 0.75)
        )
        for k in np.flatnonzero(emit[: i - first + 1]):
            d.rectangle(
                (126 + k * 1114 // span, top, 126 + (k + 1) * 1114 // span, top + 14),
                fill=ink,
            )
    cursor = 126 + (i - first) * 1114 // span
    d.line((cursor, 620, cursor, 670), fill=WARM, width=2)
    t(
        38,
        682,
        f"VPT   /   {episode}    ·    показана телеметрия записи    ·    прогноз не меняет игру    ·    без ускорения",
        15,
        SUB,
    )
    return canvas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--java", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--begin", type=int, default=4763)
    p.add_argument("--count", type=int, default=400)
    args = p.parse_args()
    with np.load(args.frames, allow_pickle=False) as z:
        x = z["x"].astype("f")
        y = z["y"]
        episode = json.loads(z["meta"].tobytes())["episode"]
    raw = np.fromfile(args.java, dtype=">f4").reshape(-1, 53)
    if not (len(raw) == len(y) and 0 <= args.begin < args.begin + args.count <= len(y)):
        raise ValueError("alignment")
    mask = raw[:, 50].astype(np.uint8)
    pred = np.zeros_like(y)
    pred[:, :7] = (mask[:, None] >> np.arange(7)) & 1
    pred[:, -2:] = raw[:, -2:]
    start = args.begin
    end = start + args.count
    key = (y[:, 0] > 0) & (y[:, 4] > 0) & (np.abs(y[:, -1]) >= 0.75)
    matched = (
        key
        & (pred[:, 0] > 0)
        & (pred[:, 4] > 0)
        & (np.abs(pred[:, -1]) >= 0.75)
        & (pred[:, -1] * y[:, -1] > 0)
    )
    focus = np.flatnonzero(matched[start:end]) + start
    miss = np.flatnonzero(key[start:end] & ~matched[start:end]) + start
    still = {}
    if len(focus):
        still[focus[len(focus) // 2]] = "hit"
    if len(miss):
        still[miss[len(miss) // 2]] = "miss"
    print(
        "ticks",
        args.count,
        "triple",
        int(key[start:end].sum()),
        "matches",
        len(focus),
        "saved",
        still,
        flush=True,
    )
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        f"{W}x{H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        "20",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "veryfast",
        "-threads",
        "1",
        "-an",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.out),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for i in range(start, end):
            frame = image(x, y, pred, i, start, end, episode)
            if i in still:
                frame.save(args.out.with_name(args.out.stem + "-" + still[i] + ".png"))
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("encoder")


if __name__ == "__main__":
    main()
