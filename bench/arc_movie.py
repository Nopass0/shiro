"""Replay eight egui encounters, with click location and timings from the runner."""

from __future__ import annotations

import argparse
import json
import subprocess
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw

from bench.lesson_movie import ACCENT, BG, FG, HI, PANEL, SOFT, font

FPS = 15
W, H = 1560, 936


def layout(image, row, k, phase, click=None):
    base = Image.new("RGB", (W, H), BG)
    base.paste(image, (12, 13))
    d = ImageDraw.Draw(base)
    x = 1163

    def write(y, text, size=24, fill=FG, bold=False):
        d.text((x, y), text, font=font(size, bold), fill=fill)

    if click:
        cx, cy = 12 + click["x"], 13 + click["y"]
        for r, c, w in ((20, FG, 2), (16, HI, 4), (3, BG, 3)):
            d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=c, width=w)
    write(37, "ШИ́РО   /   ПРАКТИКА", 19, HI, True)
    write(86, row["name"], 39, FG, True)
    write(147, f"Задание {1 + row['question']} из 2", 23, SOFT)
    for j in range(8):
        left = x + 44 * j
        d.rounded_rectangle(
            (left, 208, left + 35, 216),
            radius=4,
            fill=HI if j < k or j == k and phase == 2 else ACCENT if j == k else PANEL,
        )
    write(259, ["Входная сетка", "Ответ Ши́ро", "Проверка"][phase], 29, ACCENT, True)
    if phase == 0:
        lines = [
            "Есть три примера.",
            "В модель поступает",
            "новая сетка без",
            "готового ответа.",
        ]
    else:
        lines = textwrap.wrap(row["rule"], 22)
    for j, line in enumerate(lines):
        write(326 + j * 36, line, 24)
    d.rounded_rectangle((x, 526, W - 30, 704), radius=14, fill=PANEL)
    x += 22
    if phase == 0:
        write(562, "Эталон скрыт", 25, FG, True)
        write(615, "Ждём решение", 22, SOFT)
    else:
        write(544, f"{row['roundtrip_ms']} мс", 40, HI, True)
        write(610, "от клика до ответа", 20, SOFT)
        write(649, f"Проверено правил  {row['programs']}", 20, FG)
    x -= 22
    if phase == 2:
        write(736, "Сетки совпали", 26, HI, True)
    else:
        write(
            736,
            ("Нажимаем «Решить»" if not phase else "Открываем эталон"),
            24,
            FG,
            True,
        )
    write(824, "Windows Server 2025  /  CPU", 19, SOFT)
    write(857, "Кадры клиента egui", 19, SOFT)
    write(889, "Показ замедлен", 19, SOFT)
    return base


def render(folder, dest):
    log = json.loads((folder / "trace.json").read_text("utf8"))
    assert len(log["results"]) == 8 and len(log["events"]) == 32
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-an",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        try:
            for k, row in enumerate(log["results"]):
                assert row["question"] == k % 2
                for i, step in enumerate("abc"):
                    card = Image.open(folder / f"{k // 2}-{k % 2}-{step}.png").convert(
                        "RGB"
                    )
                    assert card.size == (1120, 910)
                    events = log["events"][8 * (k // 2) + 4 * (k % 2) :][:4]
                    for mark, count in (
                        (False, (15, 25, 27)[i]),
                        (True, 7 if i != 2 else 0),
                    ):
                        if not count:
                            continue
                        event = events[i + 2] if mark else None
                        if event:
                            assert event["text"] == ("Решить", "Показать ответ")[i]
                        frame = layout(card, row, k, i, event).tobytes()
                        for _ in range(count):
                            p.stdin.write(frame)
        finally:
            p.stdin.close()
            if p.wait():
                raise RuntimeError("ffmpeg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("destination", type=Path)
    a = parser.parse_args()
    render(a.folder, a.destination)
