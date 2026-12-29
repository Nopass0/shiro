"""Replay observed frames with a marker at the recorded policy coordinate.

No interpolation between screenshots. This is a trace viewer, not raw video.
The teacher's box and preferred point are never used as overlays.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def frame(folder, image):
    p = (folder / image).resolve()
    if p.parent != folder.resolve() or p.suffix.lower() != ".png":
        raise ValueError("expected a local screenshot")
    return p


def events(folder):
    if (folder / "shots" / "steps.jsonl").is_file():
        steps = [
            json.loads(s)
            for s in (folder / "shots" / "steps.jsonl").read_text("utf8").splitlines()
        ]
        predicted = iter(json.loads((folder / "choices.json").read_text("utf8")))
        for step in steps:
            xy = None
            if step["action"] in ("click", "scroll"):
                goal, xy, _ = next(predicted)
                if goal != step["goal"]:
                    raise ValueError("choices do not match this episode")
            yield (
                frame(folder / "shots", step["image"]),
                step["goal"],
                step["action"],
                xy,
            )
        if next(predicted, None) is not None:
            raise ValueError("too many choices")
    else:
        if (folder / "shots" / "actions.jsonl").is_file():
            folder = folder / "shots"
        for line in (folder / "actions.jsonl").read_text("utf8").splitlines():
            a = json.loads(line)
            xy = (a["x"], a["y"]) if "x" in a else None
            yield (
                frame(folder, a["image"]),
                a.get("text", a.get("key", "")),
                a["action"],
                xy,
            )


def render(folder, dest, rate, save=()):
    rows = list(events(folder))
    if not rows or not math.isfinite(rate) or not 0.1 <= rate <= 12:
        raise ValueError("need frames at a rate between 0.1 and 12")
    dest = dest.absolute()
    if dest.suffix.lower() != ".mp4" or dest.exists():
        raise ValueError("choose a new local mp4 file")
    with Image.open(rows[0][0]) as first:
        width, height = first.size
    h = height + 106
    w = width
    head = ImageFont.truetype("assets/fonts/NotoSans-Bold.ttf", 18)
    body = ImageFont.truetype("assets/fonts/NotoSans-Regular.ttf", 20)
    caption = ImageFont.truetype("assets/fonts/NotoSans-Regular.ttf", 14)
    taught = (folder / "shots" / "steps.jsonl").is_file()
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-filter_threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-framerate",
        str(rate),
        "-i",
        "-",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2,fps=12,format=yuv420p",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-crf",
        "16",
        "-preset",
        "veryfast",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    kinds = {
        "click": "Клик",
        "scroll": "Прокрутка",
        "key": "Клавиша",
        "type": "Ввод текста",
        "stop": "Завершено",
        "timeout": "Время вышло",
        "agent_error": "Ошибка агента",
        "invalid": "Недопустимое действие",
    }
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as job:
        for i, (name, text, kind, xy) in enumerate(rows, 1):
            block = Image.new("RGB", (w, h), "#101f31")
            with Image.open(name) as shot:
                if shot.size != (width, height):
                    raise ValueError("inconsistent shot size")
                block.paste(shot.convert("RGB"), (0, 0))
            draw = ImageDraw.Draw(block)
            color = "#ff5e42" if kind == "click" else "#4075ff"
            if xy:
                x, y = xy
                for r, c, b in [
                    (16, "#142238", 6),
                    (16, "white", 4),
                    (16, color, 3),
                    (4, "white", 4),
                    (3, color, 3),
                ]:
                    draw.ellipse((x - r, y - r, x + r, y + r), outline=c, width=b)
            draw.rectangle(
                (0, height, round(w * i / len(rows)), height + 3), fill="#3bdab0"
            )
            draw.text(
                (22, height + 11),
                f"ШИРО   /   {i:02d} из {len(rows)}    ·    {kinds[kind]}",
                font=head,
                fill="#79f5d1",
            )
            if xy:
                draw.text(
                    (w - 22, height + 11),
                    f"x = {xy[0]}    y = {xy[1]}",
                    font=head,
                    fill="#d1e0f6",
                    anchor="ra",
                )
            if not taught and not text:
                text = "Ши́ро выбрала точку по текущему кадру" if xy else "Конец сеанса"
            if len(text) > 98:
                text = text[:96] + "…"
            font = body if draw.textlength(text, font=body) < w - 34 else caption
            draw.text((22, height + 40), text, font=font, fill="white")
            desc = (
                "Учебный Chromium   ·   Цели шагов и ввод задаёт стенд, точки выбирает модель"
                if taught
                else "Учебный Chromium   ·   Одно поручение в начале, далее только снимки экрана"
            )
            draw.text(
                (22, height + 76),
                desc + "   ·   Повтор по кадрам",
                font=caption,
                fill="#a6c2df",
            )
            if i in save:
                block.save(dest.with_name(f"{dest.stem}-{i:02}.png"))
            job.stdin.write(np.asarray(block).tobytes())
        job.stdin.close()
        if job.wait():
            raise RuntimeError("movie")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("movie", type=Path)
    p.add_argument("--rate", type=float, default=1.25)
    p.add_argument("--save", type=int, nargs="+", default=[])
    a = p.parse_args()
    render(a.folder, a.movie, a.rate, a.save)
