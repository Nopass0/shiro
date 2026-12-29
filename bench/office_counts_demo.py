"""Воспроизводимый монтаж из журналов и снимков реальных учебных окон Windows."""

import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from bench.office_counts_report import audit
from bench.office_mail_demo import (
    AMBER,
    HEIGHT,
    LILAC,
    MINT,
    MUTE,
    NIGHT,
    WHITE,
    WIDTH,
    put,
)
from bench.office_scope_demo import lines, mark

FPS = 15


def panel(section, title, sub):
    frame = Image.new("RGB", (WIDTH, HEIGHT), NIGHT)
    d = ImageDraw.Draw(frame)
    put(
        d,
        (40, 38),
        "SHIRO    /    WINDOWS SERVER 2025    /    " + section,
        20,
        MINT,
        True,
    )
    put(d, (40, 88), title, 42, WHITE, True)
    d.line((40, 159, 1560, 159), fill="#334664", width=2)
    put(d, (40, 853), sub, 18, MUTE)
    return frame, d


def stamp(image, src, region):
    x, y, r, b = region
    scale = min((r - x) / src.width, (b - y) / src.height)
    w, h = round(scale * src.width), round(scale * src.height)
    left, top = x + (r - x - w) // 2, y + (b - y - h) // 2
    image.paste(src.resize((w, h), Image.Resampling.LANCZOS), (left, top))
    return lambda a, c: (
        round(left + a * w / src.width),
        round(top + c * h / src.height),
    )


def sheet(folder, prefix):
    info = json.loads((folder / f"{prefix}checked.json").read_bytes())
    counts = prefix == "шт-"
    selected = [2, 5] if counts else [2, 4]
    if (
        info["selected"] != selected
        or info["differences"] != 1
        or info["captures"] != 2
        or info["print_window"] + info["wm_printclient"] != 3
    ):
        raise ValueError("Нет подтверждения результата в клиенте.")
    title = "Два наименьших количества" if counts else "Два столбца с итогом -9 ₽"
    for i in (0, 2):
        frame, d = panel(
            "КЛИЕНТ НА RUST",
            title,
            "Фрагмент учебной таблицы. Тест ввёл запрос и нажал «Выбрать по окну». Ши́ро выбирает флажки по пикселям.",
        )
        # В кадре есть путь к временной папке runner, для демонстрации
        # оставляем только блок со столбцами и полями выбора.
        with Image.open(folder / f"{prefix}кадр-{i}.png") as source:
            if source.size != (1120, 870):
                raise ValueError("Неожиданный размер окна сверки")
            crop = source.crop(
                (216, 246 if i else 219, 1100, 607 if i else 586)
            ).convert("RGB")
        stamp(frame, crop, (40, 204, 1046, 707))
        put(d, (1074, 202), "ПРОСЬБА", 16, MUTE, True)
        lines(d, 1074, 246, "«" + info["question"] + "»", 476, 25)
        d.line((1074, 368, 1540, 368), fill="#334664", width=2)
        if i == 0:
            put(d, (1074, 408), "До выбора", 29, AMBER, True)
            note = (
                "Из пяти строк нужны две с самыми низкими итогами. Отрицательные значения учитываются со знаком."
                if counts
                else "Рядом с каждым названием видно три числа. Условие относится к сумме строк, выделенной зелёным."
            )
        else:
            put(d, (1074, 408), "Два совпадения", 29, MINT, True)
            note = (
                "Продажи -8 888 и остатки -8 428. Отличие от прежнего итога есть только у остатков."
                if counts
                else "У налога сумма совпала с прежней. У скидок было -8 ₽. В письмо попадут только скидки с разницей -1 ₽."
            )
        lines(d, 1074, 479, note, 470, 23)
        put(d, (1074, 690), "Файлы ещё не записаны.", 21, MUTE)
        put(d, (1074, 729), "Отправки письма нет.", 21, MUTE)
        put(
            d,
            (40, 771),
            info["transport"] + "    /    три снимка окна приложения",
            20,
            LILAC,
            True,
        )
        duration = f"{info['elapsed_ms'] / 1000:.3f}".replace(".", ",")
        put(d, (1074, 778), f"Весь тест    {duration} с", 20, MINT, True)
        yield frame, None, 59 if i == 0 else 72, "table-" + str(i)


def details(row, step, i):
    unseen = row["rule"]
    if not row["ok"]:
        if step["state"] == "click" and not step["confirmed"]:
            return "Проверочный кадр изменился. Второго щелчка не было."
        if step["state"] == "changed":
            return "Ши́ро прочла «Оттрузки» вместо «Отгрузки». Сверка с таблицей остановила выбор до первого щелчка."
        if step["state"] == "uncertain" and ["Наряды", 8048] in row["source"]:
            return "Строку «Наряды» с числом 8048 не удалось уверенно прочесть. Даже если нужные строки видны, Ши́ро пропускает всё задание."
        return "В этой попытке Ши́ро не смогла прочесть форму целиком."
    if step.get("redraw", {}) and step["redraw"]["stable"]:
        return "После перерисовки Ши́ро получила два одинаковых кадра. Числа, подписи и решение совпали с первым чтением."
    if unseen == "modified":
        changed = [
            (label, n, int(v))
            for (label, n), v in zip(row["source"], row["visible"], strict=True)
            if str(n) != v
        ]
        if len(changed) != 2 or changed[0][1:] != changed[1][:0:-1]:
            raise ValueError("Ожидался обмен двух чисел")
        x, y = changed
        return f"В файле «{x[0]}» — {x[1]}, «{y[0]}» — {y[1]}. На экране их поменяли местами. Общая сумма та же."
    if unseen == "tie":
        numbers = sorted([q for _, q in row["source"]], reverse=True)
        if numbers[1] != numbers[2]:
            raise ValueError("В этом задании нет ничьей")
        return f"Лидер набрал {numbers[0]}. На втором месте сразу две строки по {numbers[1]}. Выбрать одну без уточнения нельзя."
    if row["mode"] == "steady":
        return "Окно не переставляет элементы. Ши́ро заново проверяет отметки по снимку после каждого щелчка."
    if i == 0:
        return (
            "После первого щелчка стенд сбросит флажок и переставит строки."
            if row["mode"] == "undo"
            else "После первого щелчка расположение строк изменится. Ши́ро проверит выбор по новому снимку."
        )
    if i == 1 and row["mode"] == "undo":
        if row["pressed"][0] != row["pressed"][1] or step["checked"]:
            raise ValueError("Сброс не подтверждён")
        return "Отметка исчезла. Ши́ро находит ту же подпись на новом месте и нажимает повторно."
    threshold = row["command"].split()[-1]
    same = [label for label, v in row["source"] if str(v) == threshold]
    if unseen == "inclusive" and len(same) == 2:
        return f"«{same[0]}» и «{same[1]}» дают ровно {threshold}. Обе строки удовлетворяют условию «не меньше»."
    return "Каждая подпись и каждое число проходят сверку с файлом. Состояние флажков проверяется заново."


def win32(folder, row, title, tag):
    for i, step in enumerate(row["steps"]):
        frame, d = panel(
            "ФОРМА WIN32",
            title,
            "Замедленный монтаж снимков учебного окна. Круг указывает место зарегистрированного щелчка.",
        )
        with Image.open(folder / step["frame"]) as source:
            project = stamp(frame, source.convert("RGB"), (40, 183, 1018, 821))
        put(d, (1050, 198), "ПРОСЬБА", 16, MUTE, True)
        lines(d, 1050, 234, "«" + row["command"] + "»", 493, 25)
        d.line((1050, 329, 1552, 329), fill="#334664", width=2)
        point = None
        if step["state"] == "click" and step["confirmed"] and i < len(row["pressed"]):
            label = row["pressed"][i]
            item = next(
                v
                for v in step["proposal"]
                if (v["x"], v["y"]) == (step["x"], step["y"])
            )
            point = project(step["x"], step["y"])
            put(d, (1050, 364), f"Щелчок    ·    {label}", 28, AMBER, True)
            put(d, (1050, 419), f"Записей в строке    {item['number']}", 22, MUTE)
            put(
                d,
                (1050, 461),
                f"Уже отмечено    {step['checked']} из {len(row['wanted'])}",
                22,
                MUTE,
            )
        elif step["state"] == "done":
            put(d, (1050, 364), "Выбор проверен", 28, MINT, True)
            put(d, (1050, 419), f"Верных отметок    {len(row['actual'])}", 22, MUTE)
            put(d, (1050, 461), f"Всего щелчков    {len(row['pressed'])}", 22, MUTE)
        elif not row["ok"]:
            put(d, (1050, 364), "Задание не выполнено", 28, AMBER, True)
            put(d, (1050, 419), "Ввод остановлен", 22, MUTE)
        else:
            put(d, (1050, 364), "Без щелчков", 28, LILAC, True)
            put(d, (1050, 419), "Условие для остановки", 22, MUTE)
        note = details(row, step, i)
        if lines(d, 1050, 525, note, 490, 22) > 714:
            raise ValueError(note)
        timing = f"{step['ms']:.1f}".replace(".", ",")
        put(d, (1050, 737), f"От кадра до решения    {timing} мс", 21, MINT, True)
        put(
            d,
            (1050, 782),
            f"{row['style'][0]}    /    шрифт {row['style'][1]} пикс.",
            18,
            MUTE,
        )
        length = (
            (50 if i == 0 else 39 if i == 1 else 24)
            if point
            else (74 if i == 0 else 43)
        )
        yield frame, point, length, tag + "-" + str(i)


def summary(data):
    stats = data["summary"]
    checks = data["checks"]
    frame, d = panel(
        "ОТДЕЛЬНАЯ СЕРИЯ С ФЛАЖКАМИ",
        f"{stats['exact']} из {stats['total']} заданий",
        "Время решения исключает ввод, загрузку моделей, смену окна и ожидание следующего снимка.",
    )
    samples = [
        (
            f"{stats['positive_exact']} из {stats['positive']}",
            "выбор по порогу, точному числу или месту",
            MINT,
        ),
        (
            f"{checks['blocked']} из {checks['negative']}",
            "остановка при конфликте, пропуске или ничьей",
            MINT,
        ),
        (
            str(stats["inputs"]),
            f"щелчков по флажкам, ошибочных — {stats['wrong']}",
            WHITE,
        ),
        (
            str(checks.get("recovered", 0)),
            "заданий завершено после сброса отметки",
            LILAC,
        ),
        (
            f"{stats['median_ms']:.1f} мс".replace(".", ","),
            "медиана одного решения по снимку",
            MINT,
        ),
    ]
    for j, (value, label, color) in enumerate(samples):
        y = 221 + j * 113
        put(d, (74, y), value, 42, color, True)
        put(d, (410, y + 6), label, 30, WHITE)
    return frame, None, 90, "summary"


def pages(folder, numbers, data):
    rows = json.loads((folder / "result.json").read_bytes())["scenarios"]
    yield from sheet(numbers, "шт-" if (numbers / "шт-checked.json").exists() else "")
    if data["seed"] == 581293747:
        redraw = next(
            (
                row
                for row in rows
                if row["ok"]
                and row["mode"] == "steady"
                and row["steps"][0].get("redraw")
            ),
            None,
        )
        if redraw:
            yield from win32(
                folder, redraw, "Проверить форму после перерисовки", "redraw"
            )
    for fn, title, tag in [
        ("02-03-0.png", "Найти все значения от порога и восстановить выбор", "undo"),
        ("01-11-0.png", "Два значения поменялись местами", "modified"),
        ("01-10-0.png", "Две строки делят второе место", "tie"),
        ("00-04-0.png", "Как выглядит ошибка чтения", "error"),
    ]:
        row = next(row for row in rows if row["steps"][0]["frame"] == fn)
        if tag == "error" and (
            row["ok"]
            or not any(p["label"] == "оттрузки" for p in row["steps"][0]["proposal"])
        ):
            continue
        if tag != "error" and not row["ok"]:
            continue
        yield from win32(folder, row, title, tag)
    if data["seed"] == 581293747:
        failed = next(
            (
                row
                for row in rows
                if not row["ok"] and row["steps"][0]["state"] == "uncertain"
            ),
            None,
        )
        if failed:
            yield from win32(
                folder,
                failed,
                "Одно из девяти чисел осталось под вопросом",
                "uncertain",
            )
    yield summary(data)


def save(folder, numbers, prefix):
    data = audit(folder)
    if data["renderer"] != "Windows" or data["summary"]["total"] != 72:
        raise ValueError("Ожидается проверенный прогон Win32")
    config = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-threads",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(prefix) + ".mp4",
    ]
    with subprocess.Popen(config, stdin=subprocess.PIPE) as proc:
        try:
            for frame, point, length, key in pages(folder, numbers, data):
                if key in {
                    "table-2",
                    "undo-1",
                    "undo-5",
                    "modified-0",
                    "tie-0",
                    "error-0",
                    "uncertain-0",
                    "redraw-0",
                    "summary",
                }:
                    saved = mark(frame, point, 24) if point else frame
                    with Path(str(prefix) + "-" + key + ".png").open("xb") as out:
                        saved.save(out, format="PNG")
                raw = frame.tobytes()
                for i in range(length):
                    image = raw
                    if point and i >= length - 12:
                        image = mark(frame, point, 13 + 2 * (i + 12 - length)).tobytes()
                    proc.stdin.write(image)
        finally:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("Не удалось записать MP4")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("numbers", type=Path)
    cli.add_argument("prefix", type=Path)
    args = cli.parse_args()
    save(args.folder, args.numbers, args.prefix)
