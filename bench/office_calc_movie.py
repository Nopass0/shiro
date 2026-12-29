"""Проверка сохранённых кадров Calc и монтаж замедленного повтора."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from bench.office_calc import imported
from bench.office_calc_eval import change, generated, should_inject
from bench.office_portable import matches_book
from shira.calc_plan import Agent, Planner, Unreadable
from shira.calc_read import Grid

W, H, RATE = 1440, 900, 12
INK = "#11243B"
SEA = "#007D73"
CORAL = "#C94217"
LIGHT = "#EFF5F8"
FONT = Path("assets/fonts")
NAMES = {
    "transfer": "Исправление ввода",
    "route": "Проверка книги из браузера",
    "typo": "Исправление ввода",
    "partial": "Только указанные столбцы",
    "wrong": "Переставленные столбцы",
    "blank": "Пустые итоги",
    "unchanged": "Проверка готовых итогов",
    "missing_data": "Пропуск в исходных данных",
}


def check(folder, planner):
    result = json.loads((folder / "Проверка.json").read_bytes())
    if not result["ok"]:
        raise ValueError("В записи есть несовпадение с эталоном.")
    with tempfile.TemporaryDirectory(prefix="calc-control-") as root:
        task = generated(Path(root), result["seed"], result["mode"], result["scale"])
    if not matches_book((folder / "Исходный.xlsx").read_bytes(), task.source):
        raise ValueError("Проверь исходный учебный файл.")
    saved = (folder / "Результат.xlsx").read_bytes()
    if (
        hashlib.sha256(saved).hexdigest() != result["sha256"]
        or imported(saved) != task.expected
    ):
        raise ValueError("Проверь сохранённый XLSX.")
    return result, replay(folder, planner, task, result)


def replay(folder, planner, task, result):
    if result.get("transport") == "window":
        from shira.calc_view import NativeAgent, NativePlanner

        actor = NativeAgent(
            planner if isinstance(planner, NativePlanner) else NativePlanner(),
            task.requested,
        )
        expected_shape = (697, 1024, 3)
    else:
        actor = Agent(planner, task.requested)
        expected_shape = (480, 1200, 3)
    injected = False
    frames = []
    for i, cmd in enumerate(result["commands"]):
        image = cv2.imread(str(folder / f"{i:02}.png"))
        if image is None or image.shape != expected_shape:
            raise ValueError("Проверь размер исходного кадра.")
        try:
            action = actor.next(image)
        except Unreadable as error:
            if (
                task.mode != "missing_data"
                or cmd != {"action": "halt"}
                or str(error) != result["reason"]
            ):
                raise ValueError("При повторе появилась новая ошибка.") from error
            frames.append((image, cmd, None))
            continue
        decision = {"action": action.kind}
        if action.edit is not None:
            edit = action.edit
            decision.update(header=edit.header, rect=list(edit.rect))
            if action.kind in ("click", "refocus"):
                x, y = (
                    actor.click_point(action)
                    if result.get("retry_geometry") == "quarter"
                    else edit.center()
                )
                decision.update(x=x, y=y)
            elif action.kind == "type":
                number = edit.value
                if should_inject(task) and not injected:
                    number = change(number)
                    injected = True
                decision.update(value=edit.value, typed=number)
        if decision != cmd:
            raise ValueError("Решения по кадрам при повторе не совпали.")
        frames.append((image, cmd, action.edit))
    if (
        actor.phase != ("halted" if task.mode == "missing_data" else "done")
        or actor.readback != result["readback"]
        or actor.corrections != int(should_inject(task))
    ):
        raise ValueError("Незавершённая запись.")
    return frames


def number(n):
    return f"{n:,}".replace(",", " ")


def describe(result, commands, i, edit):
    cmd = commands[i]
    kind = cmd["action"]
    previous = commands[i - 1] if i else {}
    if kind == "cancel":
        return (
            "Отмена ввода",
            "Вижу каретку в пустой строке ниже. Нажимаю Escape и проверяю лист.",
            CORAL,
            31,
        )
    if kind == "refocus":
        return (
            "Возврат к итогу",
            "После отмены лист не изменился. Выбираю другую точку в ячейке итога.",
            CORAL,
            29,
        )
    if kind == "click":
        if previous.get("typed") != previous.get("value"):
            return (
                "Повторный щелчок",
                f"На экране {number(previous['typed'])}. По сумме строк должно быть {number(edit.value)}.",
                CORAL,
                28,
            )
        x, y = cmd["x"], cmd["y"]
        reason = (
            "Итог пуст."
            if edit.before is None
            else f"Вместо {number(edit.before)} нужно {number(edit.value)}."
        )
        return (
            f"Щелчок  ·  {x}, {y}",
            f"«{edit.header}». {reason} Выбираю ячейку в строке «Итого».",
            SEA,
            18 if i else 27,
        )
    if kind == "type":
        if cmd["typed"] != cmd["value"]:
            return (
                "Контрольная ошибка",
                f"Агент вводит {number(edit.value)}. Стенд заменяет последнюю цифру.",
                CORAL,
                22,
            )
        return (
            "Ввод + Enter",
            f"«{edit.header}». Ввожу {number(edit.value)} и проверяю следующий снимок.",
            SEA,
            15,
        )
    if kind == "halt":
        return (
            "Без ввода",
            "В столбце «Объём» пропуск. Итоги оставлены пустыми, исходные значения сохранены.",
            CORAL,
            45,
        )
    count = result["saved_cells"]
    if result["mode"] == "partial":
        message = "Изменены только запрошенные итоги. Остальные ячейки не тронуты."
    elif result["mode"] == "unchanged":
        message = "Все итоги верны. Ни одного щелчка или ввода."
    else:
        message = (
            "Итоги подтверждены на экране. В сохранённом XLSX совпали все значения."
        )
    return f"Сверено ячеек  ·  {count}", message, SEA, 30


def font(size, bold=False):
    return ImageFont.truetype(
        str(FONT / ("NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf")), size
    )


def draw_frame(result, frame, i, number, total):
    if result.get("transport") == "window":
        from bench.office_calc_native_movie import draw_native

        return draw_native(result, frame, i, number, total)
    bgr, cmd, edit = frame
    label, message, color, hold = describe(result, result["commands"], i, edit)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    grid = Grid.locate(gray)
    src = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    bottom = grid.ys[result["rows"] + 3] + 1
    right = grid.xs[4] + 1
    scale = min(1344 / right, 520 / bottom)
    crop = src.crop((0, 0, right, bottom)).resize(
        (round(right * scale), round(bottom * scale)), Image.Resampling.LANCZOS
    )
    canvas = Image.new("RGB", (W, H), LIGHT)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 85), fill=INK)
    draw.text(
        (48, 19),
        f"ШИ́РО    /    CALC      {number:02}   ·   {NAMES[result['mode']]}",
        fill="#FFFFFF",
        font=font(30, True),
    )
    draw.text(
        (W - 48, 24),
        f"Кадр {i + 1} из {len(result['commands'])}",
        anchor="ra",
        fill="#AAEBD9",
        font=font(24),
    )
    task = "Проверить итоги по столбцам    " + "   /   ".join(result["requested"])
    draw.text((48, 105), task, fill=INK, font=font(25, True))
    left, top = (W - crop.width) // 2, 155 + (520 - crop.height) // 2
    draw.rectangle(
        (left - 1, top - 1, left + crop.width, top + crop.height), fill="#90A7AF"
    )
    canvas.paste(crop, (left, top))
    if cmd.get("rect"):
        x, y, r, b = cmd["rect"]
        box = (
            left + round(scale * x),
            top + round(scale * y),
            left + round(scale * r),
            top + round(scale * b),
        )
        draw.rectangle(box, outline=color, width=3)
        if cmd["action"] == "click":
            px, py = left + round(scale * cmd["x"]), top + round(scale * cmd["y"])
            draw.ellipse(
                (px - 13, py - 13, px + 13, py + 13),
                fill="#FFFFFF",
                outline=color,
                width=4,
            )
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=color)
    draw.rectangle((0, 705, W, H), fill="#FFFFFF")
    draw.text((48, 721), label, fill=color, font=font(29, True))
    draw.text(
        (W - 48, 729),
        f"Задание {result['seed']}    ·    {number}/{total}",
        anchor="ra",
        fill="#52687B",
        font=font(21),
    )
    if draw.textlength(message, font=font(26)) > W - 96:
        raise ValueError("Подпись не помещается.")
    draw.text((48, 773), message, fill=INK, font=font(26))
    draw.text(
        (48, 846),
        f"Повтор по кадрам  ·  {result.get('os', 'Linux')}, LibreOfficeKit  ·  Снимки листа из Calc. Рамка и точка щелчка добавлены для показа.",
        fill="#52687B",
        font=font(20),
    )
    return canvas, hold


def encoding(dest):
    return [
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


def render(paths, dest, save, archive):
    if dest.exists() or (archive and archive.exists()):
        raise FileExistsError("Выбери новое имя для записи.")
    planner = Planner()
    verified = [check(folder, planner) for folder in paths]
    args = encoding(dest)
    with subprocess.Popen(args, stdin=subprocess.PIPE) as worker:
        for index, (result, frames) in enumerate(verified, 1):
            for i, frame in enumerate(frames):
                canvas, hold = draw_frame(result, frame, i, index, len(verified))
                suffix = f"{index}-{i:02}"
                if suffix in save:
                    with dest.with_name(f"{dest.stem}-{suffix}.png").open(
                        "xb"
                    ) as image:
                        canvas.save(image, format="PNG")
                rgb = canvas.tobytes()
                for _ in range(hold):
                    worker.stdin.write(rgb)
        worker.stdin.close()
        if worker.wait(timeout=60):
            raise RuntimeError("Не удалось сохранить ролик.")
    if archive:
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for i, (folder, (result, frames)) in enumerate(
                zip(paths, verified, strict=True), 1
            ):
                filenames = [
                    "Проверка.json",
                    "Исходный.xlsx",
                    "Результат.xlsx",
                    *(f"{j:02}.png" for j in range(len(frames))),
                ]
                for name in filenames:
                    z.write(folder / name, arcname=f"{i:02}-{result['seed']}/{name}")
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError("Повреждённый архив.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--save", nargs="*", default=[])
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    render(args.folders, args.destination, args.save, args.archive)


if __name__ == "__main__":
    main()
