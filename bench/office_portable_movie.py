"""Повтор успешных смен в Edge по сохранённым снимкам, а не видеозахват рабочего стола."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bench.office_portable import read
from bench.office_web.loop import FINISH
from bench.office_web.session import Session
from integrations.office.__main__ import prepare

W, H, RATE = 1504, 1056, 12
NAMES = {
    "click": "Щелчок",
    "scroll": "Прокрутка",
    "type": "Ввод",
    "key": "Клавиши",
    "stop": "Готово",
}
FONT = Path("assets/fonts")


def frames(folder):
    result = json.loads(read(folder / "Проверка.json"))
    if (
        not result["ok"]
        or not result["reviewed"]
        or not result["download_verified"]
        or result["system"] != "Windows"
        or not result["browser"].startswith("Edg/")
    ):
        raise ValueError("Нужна завершённая запись учебного сеанса Edge на Windows.")
    actor = prepare()
    with tempfile.TemporaryDirectory(prefix="office-film-") as root:
        task = Session(root, result["seed"], defer_review=True).case.brief + FINISH
    records = read(folder / "Кадры" / "actions.jsonl").splitlines()
    if result["trace_truncated"] or result["frames_saved"] != len(records):
        raise ValueError("Журнал смены обрезан.")
    pending = None
    for index, line in enumerate(records, 1):
        row = json.loads(line)
        name = f"{index:04d}.png"
        if row.pop("image") != name:
            raise ValueError("Неверная нумерация кадров.")
        source = folder / "Кадры" / name
        image = read(source, 12 * 1024**2)
        if actor(image, task if index == 1 else None) != row:
            raise ValueError(f"На шаге {index} решение при повторе изменилось.")
        stage, after = actor.notes[-1][:2]
        project = actor.vars["project"]
        caption = actor.last_goal
        kind = row["action"]
        hold = 4 if kind == "scroll" else 5
        if kind == "type":
            caption = "Ввод текста — " + row["text"]
            hold = 7
        if kind == "stop":
            caption = "Все 10 проверок пройдены. Скачанный черновик совпал с сохранённым. Отправки нет."
            hold = 18
        elif kind == "key":
            if not pending or row["key"] != "Control+a":
                raise ValueError("Неожиданная клавиша.")
            caption = f"В поле {pending} ₽. Ши́ро видит расхождение и нажимает Ctrl+A."
            hold = 17
        elif kind == "type" and row["text"].isdecimal():
            value = row["text"]
            if pending:
                caption = f"Выделение видно. Ши́ро исправляет сумму на {value} ₽."
                hold = 15
            elif result["injected_typo"]:
                pending = value[:-1] + str((int(value[-1]) + 1) % 10)
                caption = f"Ши́ро вводит {value} ₽. Для проверки стенд подменяет последнюю цифру."
                hold = 14
            else:
                caption = f"Общая сумма из таблицы — {value} ₽."
        elif stage == 35 and pending:
            caption = f"После исправления сумма {actor.vars['amount']} ₽ совпала с итогом таблицы."
            hold = 17
        elif stage == 6 and after == 8:
            caption = f"Выбрано согласованное письмо от «{actor.vars['sender']}» за {actor.vars['stamp']}."
            hold = 14
        elif stage == 13 and after == 15:
            caption = f"У копии совпадают проект, отправитель и дата выпуска — {actor.vars['stamp']}."
            hold = 13
        elif stage == 10:
            caption = "Второй файл не совпал с оригиналом. Ши́ро ищет копию в хранилище."
            hold = 14
        elif stage == 16:
            caption = "Хранилище занято. Ши́ро пробует восстановить файл ещё раз."
            hold = 12
        elif stage == 20:
            caption = "Оба вложения проверены. Можно открыть таблицу."
            hold = 10
        elif stage == 27:
            caption = f"Ши́ро сверяет итог {actor.vars['amount']} ₽ с суммой строк и сохраняет книгу."
            hold = 14
        elif stage == 44:
            caption = "Загрузка локального черновика с книгой и отчётом для проверки."
            hold = 12
        elif index == 1:
            caption = f"Проект «{project}». Поручение поступает один раз, дальше Ши́ро видит только кадры."
            hold = 15
        elif index == 2:
            hold = 18
        yield result, source, row, project, caption, hold


def render(folders, dest, save):
    if dest.exists() or dest.suffix.lower() != ".mp4" or not folders:
        raise ValueError("Укажи новую локальную запись MP4.")
    banner = ImageFont.truetype(str(FONT / "NotoSans-Bold.ttf"), 22)
    label = ImageFont.truetype(str(FONT / "NotoSans-Regular.ttf"), 20)
    title = ImageFont.truetype(str(FONT / "NotoSans-Bold.ttf"), 25)
    command = [
        "ffmpeg",
        "-n",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-framerate",
        str(RATE),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "15",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for episode, folder in enumerate(folders, 1):
            for i, (result, src, row, project, caption, hold) in enumerate(
                frames(folder), 1
            ):
                amount = result["frames_saved"]
                kind = row["action"]
                color = "#6CE7CA" if episode % 2 else "#B7BCFF"
                canvas = Image.new("RGB", (W, H), "#101C2C")
                draw = ImageDraw.Draw(canvas)
                with Image.open(src) as shot:
                    if (
                        shot.size != (result["width"], result["height"])
                        or shot.width > W
                        or shot.height > 848
                    ):
                        raise ValueError("Неожиданный размер сохранённой страницы.")
                    left, top = (W - shot.width) // 2, 55 + (848 - shot.height) // 2
                    canvas.paste(shot.convert("RGB"), (left, top))
                draw.text(
                    (37, 11),
                    f"ШИ́РО    /    {episode:02d}     «{project}»",
                    fill=color,
                    font=banner,
                )
                draw.text(
                    (W - 37, 12),
                    "Microsoft Edge    ·    Windows Server 2025    ·    Учебная смена",
                    anchor="ra",
                    font=label,
                    fill="#DFE8F2",
                )
                draw.rounded_rectangle((37, 911, W - 37, 915), radius=2, fill="#374455")
                draw.rounded_rectangle(
                    (37, 911, 37 + round((W - 74) * i / amount), 915),
                    radius=2,
                    fill=color,
                )
                draw.text(
                    (37, 924),
                    f"{i:02d} / {amount}    ·    {NAMES[kind]}",
                    fill=color,
                    font=banner,
                )
                if "x" in row:
                    x, y = row["x"] + left, row["y"] + top
                    marker = "#F65021" if kind == "click" else "#2356FF"
                    for radius, ink, thickness in [
                        (17, "#142238", 5),
                        (16, "white", 4),
                        (15, marker, 3),
                        (4, "white", 4),
                        (3, marker, 3),
                    ]:
                        draw.ellipse(
                            (x - radius, y - radius, x + radius, y + radius),
                            outline=ink,
                            width=thickness,
                        )
                    position = f"x = {row['x']}     y = {row['y']}"
                    if kind == "scroll":
                        position += f"     вниз на {row['dy']}"
                    draw.text(
                        (W - 37, 925), position, font=label, fill="#DFE8F2", anchor="ra"
                    )
                if draw.textlength(caption, font=title) > W - 78:
                    raise ValueError("Длинная подпись — " + caption)
                draw.text((37, 958), caption, fill="white", font=title)
                summary = f"Повтор по кадрам с переменным темпом    ·    {sum(result['actions'].values())} действий за {result['wall_ms'] / 1000:.2f} с    ·    Экран {result['width']}×{result['height']}".replace(
                    ".", ","
                )
                draw.text((37, 1005), summary, font=label, fill="#B7C9DE")
                if f"{episode}-{i:02d}" in save:
                    destination = dest.with_name(f"{dest.stem}-{episode}-{i:02d}.png")
                    with destination.open("xb") as stream:
                        canvas.save(stream, format="PNG")
                buffer = np.asarray(canvas).tobytes()
                for _ in range(hold):
                    process.stdin.write(buffer)
        process.stdin.close()
        if process.wait():
            raise RuntimeError("Ошибка кодирования MP4.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movie", type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--save", nargs="+", default=[])
    args = parser.parse_args()
    render(args.folders, args.movie, set(args.save))
